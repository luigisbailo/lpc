"""
Metrics of the penultimate-layer representations: differential entropy
(Kozachenko-Leonenko), coefficients of variation, collapse statistics, class
separation ratio, binarity (per-node Gaussian mixtures), and input-gradient
norms of the logit margin.
"""

import math
import warnings
from math import log, pi

import numpy as np
from scipy.linalg import pinv
from scipy.special import digamma, gammaln
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
EPSILON = 1e-10

# Samples used by get_entropy: the k-NN search and digamma(N) use the same N.
MAX_SAMPLES_ENTROPY = 10000


# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------

def log_volume_unit_ball_l2(d):
    """
    Compute the logarithm of the volume of a unit L2 ball in d dimensions.
    """
    return (d / 2.0) * log(pi) - gammaln(d / 2.0 + 1.0)


def _sklearn_kth_neighbor_distances(data, k, algorithm):
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm=algorithm)
    nbrs.fit(data)
    distances, _ = nbrs.kneighbors(data)
    return distances[:, -1]


def _compute_kth_neighbor_distances(data, k, dim_threshold, batch_size):
    """
    Euclidean distance from each sample to its k-th nearest neighbor (the sample itself excluded).

    The search is exact: scikit-learn's BallTree up to dim_threshold dimensions; above
    that, FAISS IndexFlatL2 (on GPU if one is available, else on CPU) or, if faiss is not
    installed, scikit-learn brute force.
    """
    n_samples, n_dimensions = data.shape

    if n_dimensions <= dim_threshold:
        return _sklearn_kth_neighbor_distances(data, k, algorithm="ball_tree")

    try:
        import faiss
    except ImportError:
        return _sklearn_kth_neighbor_distances(data, k, algorithm="brute")

    data = np.ascontiguousarray(data, dtype=np.float32)
    index = faiss.IndexFlatL2(n_dimensions)
    if faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(data)

    # Process in batches
    sq_distances = []
    for i in range(0, n_samples, batch_size):
        batch_sq_distances, _ = index.search(data[i:i + batch_size], k + 1)
        sq_distances.append(batch_sq_distances[:, -1])

    # IndexFlatL2 returns squared L2 distances
    return np.sqrt(np.maximum(np.concatenate(sq_distances).astype(np.float64), 0.0))


def get_entropy(evaluations, k, base=None, dim_threshold=512, batch_size=128, normalize=False, normalize_by_nodes=True):
    """Estimate differential entropy using the Kozachenko–Leonenko estimator.

    H = digamma(N) - digamma(k) + log(V_d) + d * mean_i log(eps_i), where eps_i is the
    Euclidean distance from sample i to its k-th nearest neighbor and V_d the volume of
    the unit ball in d dimensions. At most MAX_SAMPLES_ENTROPY random samples are used.

    Args:
        evaluations (dict): Evaluation outputs containing at least `x_penultimate`.
        k (int): Number of neighbors for the estimator.
        base (float | None): Logarithm base. If ``None`` natural log is used.
        dim_threshold (int): Dimension above which the k-NN search uses FAISS instead of a BallTree.
        batch_size (int): Batch size for FAISS queries.
        normalize (bool): Whether to standardize each feature (zero mean, unit variance)
            before computing distances, as for the paper's H (normalize=True).
        normalize_by_nodes (bool): Whether to divide the entropy by the feature dimension.

    Returns:
        float: Estimated entropy (optionally divided by the feature dimension).
    """
    data = evaluations["x_penultimate"].astype(np.float32)
    if normalize:
        data = StandardScaler().fit_transform(data)

    n_samples, n_dimensions = data.shape

    if n_samples > MAX_SAMPLES_ENTROPY:
        print(f"Subsampling from {n_samples} to {MAX_SAMPLES_ENTROPY} for entropy computation")
        indices = np.random.choice(n_samples, MAX_SAMPLES_ENTROPY, replace=False)
        data = data[indices]
        n_samples = MAX_SAMPLES_ENTROPY

    kth_dists = _compute_kth_neighbor_distances(data, k, dim_threshold, batch_size)
    kth_dists += EPSILON  # Avoid log(0)
    avg_log_dist = np.mean(np.log(kth_dists))

    c_d = log_volume_unit_ball_l2(n_dimensions)
    const = digamma(n_samples) - digamma(k) + c_d

    if base is None:
        entropy = const + n_dimensions * avg_log_dist
    else:
        entropy = (const + n_dimensions * avg_log_dist) / math.log(base)

    if normalize_by_nodes:
        entropy /= n_dimensions

    return entropy


def get_coeff_var(evaluations):
    """Compute coefficient-of-variation metrics for the penultimate layer.

    Args:
        evaluations (dict): Evaluation outputs containing `x_penultimate`.

    Returns:
        tuple[float, float, float]: (coeff_var_norm, coeff_var_abs, norm_mean): the
        coefficient of variation of the representation norms, the coefficient of
        variation of the absolute values of all representation entries, and the
        mean representation norm.
    """
    x_penultimate = evaluations["x_penultimate"]

    # For very large datasets, subsample for efficiency
    max_samples = 10000000
    if x_penultimate.shape[0] > max_samples:
        print(f"Subsampling from {x_penultimate.shape[0]} to {max_samples} for coefficient of variation")
        indices = np.random.choice(x_penultimate.shape[0], max_samples, replace=False)
        x_penultimate = x_penultimate[indices]

    # Compute norms using float64 for numerical stability
    norms = np.linalg.norm(x_penultimate.astype(np.float64), axis=1)
    abs_values = np.abs(x_penultimate.astype(np.float64))

    norm_mean = np.mean(norms)
    coeff_var_norm = np.std(norms) / norm_mean if norm_mean != 0 else 0.0

    abs_mean = np.mean(abs_values)
    abs_std = np.std(abs_values)
    coeff_var_abs = abs_std / abs_mean if abs_mean != 0 else 0.0

    return coeff_var_norm, coeff_var_abs, norm_mean


def get_collapse_metrics(evaluations):
    """Calculate several collapse metrics on the penultimate layer features.

    Samples are grouped by their predicted class (`y_predicted`), not by their
    ground-truth label; the classes considered are those that occur in `y_label`.

    Args:
        evaluations (dict): Evaluation outputs with `x_penultimate`, `y_predicted`, and `y_label`.

    Returns:
        dict: Collapse statistics: within-class variation Tr(Sigma_W Sigma_B^+) / K (NC1),
        also divided by the feature dimension, equiangularity, maximal-angle deviation,
        equinorm, and the mean entry of the within-class covariance Sigma_W.
    """
    x_penultimate = evaluations["x_penultimate"]
    y_predicted = evaluations["y_predicted"]
    y_label = evaluations["y_label"]

    global_mean = np.mean(x_penultimate, axis=0)
    class_mean_centered = []
    sigma_w_list = []
    sigma_b_list = []

    unique_labels = np.unique(y_label)
    for label in unique_labels:
        selection = (y_predicted == label)
        if np.sum(selection) > 0:
            class_mean = np.mean(x_penultimate[selection], axis=0)
            centered_mean = class_mean - global_mean
            class_mean_centered.append(centered_mean)
            sigma_w_list.append(np.cov(x_penultimate[selection].T))
            sigma_b_list.append(np.outer(centered_mean, centered_mean))

    class_mean_centered = np.stack(class_mean_centered, axis=0)
    sigma_w = np.mean(np.stack(sigma_w_list, axis=0), axis=0)
    sigma_b = np.mean(np.stack(sigma_b_list, axis=0), axis=0)
    within_class_variation = np.trace(sigma_w @ pinv(sigma_b)) / len(class_mean_centered)
    within_class_variation_weighted = within_class_variation / x_penultimate.shape[1]
    sigma_w_mean = np.mean(sigma_w)

    n_classes = len(class_mean_centered)
    cosines = []
    cosines_max = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            vec_i = class_mean_centered[i]
            vec_j = class_mean_centered[j]
            norm_product = np.linalg.norm(vec_i) * np.linalg.norm(vec_j)
            cosine_sim = np.dot(vec_i, vec_j) / norm_product if norm_product != 0 else 0.0
            cosines.append(cosine_sim)
            cosines_max.append(np.abs(cosine_sim + 1.0 / (n_classes - 1)))

    equiangular = np.std(cosines) if cosines else 0.0
    maxangle = np.mean(cosines_max) if cosines_max else 0.0
    class_norms = np.linalg.norm(class_mean_centered, axis=1)
    equinorm = np.std(class_norms) / np.mean(class_norms) if np.mean(class_norms) != 0 else 0.0

    return {
        "within_class_variation": within_class_variation,
        "within_class_variation_weighted": within_class_variation_weighted,
        "equiangular": equiangular,
        "maxangle": maxangle,
        "equinorm": equinorm,
        "sigma_w": sigma_w_mean,
    }


def get_distance_margins(evaluations, max_samples=10000):
    """
    Class separation ratio of each sample: the distance to the nearest other-class
    centroid divided by the distance to its own class centroid.

    Classes, centroids and each sample's own class are defined by the predicted labels
    (`y_predicted`), not by the ground-truth labels. At most max_samples random samples
    are used.

    Returns:
        dict: distance_ratios (per sample) and average_distance_ratio (mean of the finite ratios).
    """
    x_penultimate = evaluations["x_penultimate"]
    y_predicted = evaluations["y_predicted"]

    # If we have too many samples, subsample to reduce computation
    if x_penultimate.shape[0] > max_samples:
        print(f"Subsampling from {x_penultimate.shape[0]} to {max_samples} for distance margins")
        indices = np.random.choice(x_penultimate.shape[0], max_samples, replace=False)
        x_penultimate = x_penultimate[indices]
        y_predicted = y_predicted[indices]

    unique_classes = np.unique(y_predicted)
    num_classes = len(unique_classes)

    # Create a class index mapping for faster lookup
    class_to_idx = {c: i for i, c in enumerate(unique_classes)}

    # Compute all centroids once
    centroids = np.zeros((num_classes, x_penultimate.shape[1]))
    for label in unique_classes:
        mask = (y_predicted == label)
        if np.sum(mask) > 0:
            centroids[class_to_idx[label]] = np.mean(x_penultimate[mask], axis=0)

    # Process in batches to avoid memory issues
    batch_size = 1000
    num_samples = x_penultimate.shape[0]
    distance_ratios = np.zeros(num_samples)

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_samples = x_penultimate[start_idx:end_idx]
        batch_labels = y_predicted[start_idx:end_idx]

        # Calculate distances to all centroids for each sample in the batch
        distances = np.sqrt(((batch_samples[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2).sum(axis=2))

        for i, label in enumerate(batch_labels):
            true_centroid_idx = class_to_idx[label]
            distance_to_centroid = distances[i, true_centroid_idx]

            # Create a mask for other class centroids
            other_centroids_mask = np.ones(num_classes, dtype=bool)
            other_centroids_mask[true_centroid_idx] = False

            if np.sum(other_centroids_mask) > 0:
                min_distance_to_other = np.min(distances[i, other_centroids_mask])
                ratio = min_distance_to_other / distance_to_centroid if distance_to_centroid > 0 else np.inf
                distance_ratios[start_idx + i] = ratio

    return {
        "distance_ratios": distance_ratios,
        "average_distance_ratio": np.mean(distance_ratios[distance_ratios != np.inf]),  # Exclude inf values
    }


def get_binarity_metrics(evaluations, max_samples=10000):
    """
    Calculate binarity metrics using Gaussian Mixture Models for each feature dimension.

    For each standardized dimension of the penultimate layer, a two-component GMM is fit;
    its log-likelihood score and the peak separation |mu_1 - mu_2| / mean(sigma_1, sigma_2)
    are summarized over the dimensions. At most max_samples random samples are used.
    """
    x_penultimate = evaluations["x_penultimate"]

    n_samples, n_features = x_penultimate.shape
    if n_samples > max_samples:
        print(f"Subsampling from {n_samples} to {max_samples} for binarity metrics calculation")
        indices = np.random.choice(n_samples, max_samples, replace=False)
        x_penultimate = x_penultimate[indices]

    scores = []
    stds_list = []
    peaks_distance_list = []

    for d in range(n_features):
        feature = x_penultimate[:, d].reshape(-1, 1)
        scaled_feature = StandardScaler().fit_transform(feature)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gmm = GaussianMixture(n_components=2)
                gmm.fit(scaled_feature)
        except Exception as e:
            raise RuntimeError(f"Error in GMM fit for feature {d}: {e}") from e

        scores.append(gmm.score(scaled_feature))
        means = gmm.means_.flatten()
        stds = np.sqrt(gmm.covariances_.flatten())
        stds_list.append(stds)
        avg_std = np.mean(stds)
        peaks_distance_list.append(np.abs(means[0] - means[1]) / avg_std if avg_std != 0 else 0.0)

    scores = np.array(scores)
    stds_list = np.array(stds_list)
    peaks_distance_list = np.array(peaks_distance_list)

    score_mean = np.mean(scores)
    stds_mean = np.mean(stds_list)
    peaks_distance_mean = np.mean(peaks_distance_list)
    score_min = np.min(scores)
    peaks_distance_min = np.min(peaks_distance_list)
    arg_score_av = int(np.argmin(np.abs(scores - score_mean)))
    arg_peaks_distance_av = int(np.argmin(np.abs(peaks_distance_list - peaks_distance_mean)))

    return {
        "score_mean": score_mean,
        "score_min": score_min,
        "stds_mean": stds_mean,
        "peaks_distance_mean": peaks_distance_mean,
        "peaks_distance_min": peaks_distance_min,
        "arg_score_av": arg_score_av,
        "arg_peaks_distance_av": arg_peaks_distance_av,
    }


# -----------------------------------------------------------------------------
# Lipschitz Estimation Functions
# -----------------------------------------------------------------------------

def _compute_gradient_norm_batch(model: nn.Module, x_batch: torch.Tensor, y_batch: torch.Tensor, device: torch.device):
    """
    L2 norm of the gradient of the logit difference (true_logit - max_other_logit)
    with respect to the input, for each sample of a batch.

    Args:
        model: The neural network model.
        x_batch: Input batch tensor.
        y_batch: True label batch tensor.
        device: Device to run computations on.

    Returns:
        Numpy array of gradient norms for each sample in the batch.
    """
    model.eval()
    x_batch = x_batch.clone().detach().to(device).requires_grad_(True)
    y_batch = y_batch.to(device)

    # Gradients are needed only with respect to the input
    original_param_req_grad = {}
    for name, param in model.named_parameters():
        original_param_req_grad[name] = param.requires_grad
        param.requires_grad_(False)

    with torch.enable_grad():
        outputs = model(x_batch)

    for name, param in model.named_parameters():
        param.requires_grad_(original_param_req_grad[name])

    if isinstance(outputs, dict) and 'x_output' in outputs:
        logits = outputs['x_output']
    elif isinstance(outputs, torch.Tensor):
        logits = outputs
    else:
        raise TypeError(f"Unexpected model output type: {type(outputs)}")

    if logits.shape[0] != y_batch.shape[0]:
        warnings.warn(f"Logits batch size ({logits.shape[0]}) != Labels batch size ({y_batch.shape[0]}). Skipping batch.", stacklevel=2)
        return np.array([], dtype=np.float32)

    batch_size = x_batch.shape[0]

    # Margin between the true-class logit and the largest other logit
    true_logits = logits[torch.arange(batch_size), y_batch]
    masked_logits = logits.clone()
    masked_logits[torch.arange(batch_size), y_batch] = -float('inf')
    max_other_logits, _ = masked_logits.max(dim=1)
    logit_diffs = true_logits - max_other_logits

    # Non-finite differences (e.g., a single class) get a gradient norm of 0
    valid_diffs_mask = torch.isfinite(logit_diffs)
    if not valid_diffs_mask.all():
        warnings.warn("Found non-finite logit differences. Setting gradient norm to 0 for these.", stacklevel=2)

    grads = None
    if valid_diffs_mask.any():
        # In eval mode the samples are independent, so the gradient of the sum
        # gives the gradient of each sample's logit difference.
        grads = torch.autograd.grad(
            outputs=logit_diffs[valid_diffs_mask].sum(),
            inputs=x_batch,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )[0]

    grad_norms = np.zeros(batch_size, dtype=np.float32)
    if grads is not None:
        norms_tensor = torch.linalg.norm(grads.view(batch_size, -1), dim=1)
        grad_norms[valid_diffs_mask.cpu().numpy()] = norms_tensor[valid_diffs_mask].cpu().numpy()
    else:
        warnings.warn("All logit differences were non-finite. All gradient norms set to 0.", stacklevel=2)

    return grad_norms


def estimate_lipschitz_gradient_norm_stream(model: nn.Module, loader: torch.utils.data.DataLoader, max_batches: int = None, device: torch.device = None):
    """
    Maximum and average L2 norm of the gradient of the logit difference
    (true_logit - max_other_logit) with respect to the input, computed batch by
    batch over a DataLoader.

    Args:
        model: The neural network model.
        loader: DataLoader yielding batches of (inputs, labels).
        max_batches: Maximum number of batches to process. Processes all if None.
        device: The torch device ('cuda', 'cpu', etc.) to use. Auto-detects if None.

    Returns:
        Dictionary containing:
            - 'max_gradient_norm': The maximum observed gradient norm across processed batches.
            - 'average_gradient_norm': The average observed gradient norm across processed samples.
            - 'num_samples_used': Total number of samples processed.
            - 'num_batches_used': Total number of batches processed.
        Gradient norms that are not finite or not above 1e-9 are excluded from the
        maximum and the average.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.to(device)
    model.eval()

    all_grad_norms = []
    num_samples_processed = 0
    num_batches_processed = 0

    print("Estimating gradient norms using DataLoader...")
    with torch.no_grad():  # Gradients are enabled only inside each batch computation
        for batch_idx, batch_data in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                print(f"Reached max_batches limit ({max_batches}). Stopping.")
                break

            if isinstance(batch_data, (list, tuple)) and len(batch_data) >= 2:
                x_batch, y_batch = batch_data[0], batch_data[1]
            elif isinstance(batch_data, dict) and 'image' in batch_data and 'label' in batch_data:
                x_batch, y_batch = batch_data['image'], batch_data['label']
            else:
                warnings.warn(f"Skipping batch {batch_idx}: Unexpected data format from DataLoader: {type(batch_data)}", stacklevel=2)
                continue

            if not isinstance(x_batch, torch.Tensor) or not isinstance(y_batch, torch.Tensor):
                warnings.warn(f"Skipping batch {batch_idx}: Expected tensors, got {type(x_batch)}, {type(y_batch)}", stacklevel=2)
                continue

            y_batch = y_batch.long()

            with torch.enable_grad():
                batch_grad_norms = _compute_gradient_norm_batch(model, x_batch, y_batch, device)

            if len(batch_grad_norms) > 0:
                all_grad_norms.extend(batch_grad_norms)
                num_samples_processed += len(batch_grad_norms)

            num_batches_processed += 1

    if not all_grad_norms:
        warnings.warn("No valid gradient norms were computed across all batches. Returning zero estimates.", stacklevel=2)
        max_norm = 0.0
        avg_norm = 0.0
    else:
        all_grad_norms_np = np.array(all_grad_norms)
        valid_norms = all_grad_norms_np[np.isfinite(all_grad_norms_np) & (all_grad_norms_np > 1e-9)]

        if len(valid_norms) == 0:
            warnings.warn("All computed gradient norms were non-finite or zero. Returning zero estimates.", stacklevel=2)
            max_norm = 0.0
            avg_norm = 0.0
        else:
            max_norm = np.max(valid_norms)
            avg_norm = np.mean(valid_norms)

    return {
        "max_gradient_norm": float(max_norm),
        "average_gradient_norm": float(avg_norm),
        "num_samples_used": num_samples_processed,
        "num_batches_used": num_batches_processed,
    }
