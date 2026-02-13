import cv2
import numpy as np
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
from tqdm import tqdm
from PIL import Image
import torch
import logging
from moviepy import VideoFileClip
import time
from functools import wraps
import gc

# ==================== TIMING DECORATOR ====================
def time_function(func):
    """Decorator to measure and print function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        print(f"⏱️  {func.__name__}: {execution_time:.4f} seconds")
        return result
    return wrapper

# ==================== CLIP-BASED SIMILARITY ====================
def compute_clip_similarity(features1, features2):
    """Compute cosine similarity between CLIP features."""
    # Normalize features
    features1_norm = features1 / np.linalg.norm(features1, axis=-1, keepdims=True)
    features2_norm = features2 / np.linalg.norm(features2, axis=-1, keepdims=True)
    
    # Compute cosine similarity
    if len(features1_norm.shape) == 1:
        features1_norm = features1_norm.reshape(1, -1)
    if len(features2_norm.shape) == 1:
        features2_norm = features2_norm.reshape(1, -1)
    
    similarity = np.dot(features1_norm, features2_norm.T)
    return np.mean(similarity)

def clip_feature_similarity(frame_features, clusters, merge_cluster_indices):
    """
    Calculate similarity metrics using CLIP features before and after cluster merging.
    Simplified version using only CLIP features instead of captions.
    """
    # Validate inputs
    if len(frame_features) == 0 or len(clusters) == 0:
        return clusters.copy(), 0.0, 0.0
    
    # Get cluster masks
    cluster_i_mask = clusters == merge_cluster_indices[0]
    cluster_j_mask = clusters == merge_cluster_indices[1]
    
    # Check if clusters exist
    if not np.any(cluster_i_mask) or not np.any(cluster_j_mask):
        return clusters.copy(), 0.0, 0.0
    
    # Get features for each cluster
    cluster_i_features = frame_features[cluster_i_mask]
    cluster_j_features = frame_features[cluster_j_mask]
    
    # Compute cluster centroids in feature space
    cluster_i_centroid = np.mean(cluster_i_features, axis=0)
    cluster_j_centroid = np.mean(cluster_j_features, axis=0)
    
    # Calculate intra-cluster similarities (how cohesive each cluster is)
    cluster_i_sim = np.mean([compute_clip_similarity(f, cluster_i_centroid) 
                             for f in cluster_i_features])
    cluster_j_sim = np.mean([compute_clip_similarity(f, cluster_j_centroid) 
                             for f in cluster_j_features])
    cluster_ij_sim_avg = (cluster_i_sim + cluster_j_sim) / 2
    
    # Merge clusters
    merged_cluster = clusters.copy()
    merged_cluster[cluster_j_mask] = merge_cluster_indices[0]
    
    # Calculate merged cluster similarity
    merged_mask = merged_cluster == merge_cluster_indices[0]
    merged_features = frame_features[merged_mask]
    merged_centroid = np.mean(merged_features, axis=0)
    
    merged_cluster_sim = np.mean([compute_clip_similarity(f, merged_centroid) 
                                  for f in merged_features])
    
    return merged_cluster, merged_cluster_sim, cluster_ij_sim_avg

# ==================== OPTIMIZED STRUCTURAL SIMILARITY ====================
@time_function
def structural_similarity_filter(frames, keyframe_indices, threshold=0.95):
    """
    Filter keyframes based on structural similarity to remove redundant frames.
    Optimized with vectorized operations and early termination.
    """
    if len(frames) <= 5:
        return list(keyframe_indices)
    
    keyframe_indices = np.array(keyframe_indices)
    
    def extract_structural_features(frame):
        """Extract structural features from a single frame."""
        # Ensure frame is uint8
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
        
        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        
        # Edge density using Canny
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / max(edges.size, 1)
        
        # Gradient magnitude
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2).mean()
        
        # Resize for consistent comparison
        resized = cv2.resize(gray, (64, 64))
        
        return resized.astype(np.float32), edge_density, gradient_magnitude
    
    # Extract features for all frames
    structural_features = [extract_structural_features(frame) for frame in frames]
    
    # Filter based on structural similarity
    final_indices = [keyframe_indices[0]]  # Always keep first frame
    
    for i in range(1, len(keyframe_indices)):
        current_frame, curr_edge, curr_grad = structural_features[i]
        is_redundant = False
        
        for final_idx in final_indices:
            # Find the feature index
            ref_idx_positions = np.where(keyframe_indices == final_idx)[0]
            if len(ref_idx_positions) == 0:
                continue
            feature_idx = ref_idx_positions[0]
            
            ref_frame, ref_edge, ref_grad = structural_features[feature_idx]
            
            # Quick check: edge density difference
            edge_diff = abs(curr_edge - ref_edge) / max(curr_edge, ref_edge, 1e-6)
            if edge_diff > 0.5:
                continue
            
            # Structural similarity using normalized cross-correlation
            norm_corr = cv2.matchTemplate(current_frame, ref_frame, cv2.TM_CCOEFF_NORMED)[0, 0]
            
            if norm_corr > threshold:
                is_redundant = True
                break
            
            # Combined similarity check
            edge_similarity = 1 - abs(curr_edge - ref_edge) / max(curr_edge, ref_edge, 1e-6)
            grad_similarity = 1 - abs(curr_grad - ref_grad) / max(curr_grad, ref_grad, 1e-6)
            combined_similarity = 0.5 * norm_corr + 0.3 * edge_similarity + 0.2 * grad_similarity
            
            if combined_similarity > threshold:
                is_redundant = True
                break
        
        if not is_redundant:
            final_indices.append(keyframe_indices[i])
    
    return sorted(final_indices)

# ==================== ADAPTIVE KEYFRAME SELECTION ====================
def adaptive_keyframe_selection(frames, frame_features, target_min=5, target_max=40):
    """
    Adaptively select keyframes to meet target range constraints.
    """
    n_frames = len(frames)
    
    if n_frames <= target_min:
        return list(range(n_frames))
    
    # If we have too many frames, we need to be more selective
    if n_frames <= target_max:
        # Use all frames if within target range
        return list(range(n_frames))
    
    # Calculate optimal k for clustering based on target range
    optimal_k = min(target_max, max(target_min, int(np.sqrt(n_frames))))
    
    # Perform clustering with adaptive k
    best_labels, best_centers, k, keyframe_indices = kmeans_silhouette(
        frame_features, k=optimal_k
    )
    
    # If we got too few keyframes, add more diverse frames
    if len(keyframe_indices) < target_min:
        keyframe_indices = ensure_minimum_keyframes(
            frames, frame_features, keyframe_indices, target_min
        )
    
    # If we got too many keyframes, reduce them
    elif len(keyframe_indices) > target_max:
        keyframe_indices = reduce_keyframes(
            frames, frame_features, keyframe_indices, target_max
        )
    
    return sorted(keyframe_indices)

def ensure_minimum_keyframes(frames, frame_features, current_indices, target_min):
    """
    Ensure we have at least target_min keyframes by adding diverse frames.
    """
    current_indices = list(current_indices)
    n_needed = target_min - len(current_indices)
    
    if n_needed <= 0:
        return current_indices
    
    # Get remaining frame indices
    all_indices = set(range(len(frames)))
    remaining_indices = list(all_indices - set(current_indices))
    
    if not remaining_indices:
        return current_indices
    
    # Calculate diversity scores for remaining frames
    current_features = frame_features[current_indices]
    remaining_features = frame_features[remaining_indices]
    
    # Find most diverse remaining frames
    diversity_scores = []
    for i, remaining_idx in enumerate(remaining_indices):
        remaining_feature = remaining_features[i]
        
        # Calculate minimum distance to existing keyframes
        min_dist = float('inf')
        for current_feature in current_features:
            dist = np.linalg.norm(remaining_feature - current_feature)
            min_dist = min(min_dist, dist)
        
        diversity_scores.append((min_dist, remaining_idx))
    
    # Sort by diversity (highest first) and take needed frames
    diversity_scores.sort(reverse=True)
    additional_indices = [idx for _, idx in diversity_scores[:n_needed]]
    
    return current_indices + additional_indices

def reduce_keyframes(frames, frame_features, current_indices, target_max):
    """
    Reduce keyframes to target_max by removing most similar frames.
    """
    current_indices = list(current_indices)
    n_to_remove = len(current_indices) - target_max
    
    if n_to_remove <= 0:
        return current_indices
    
    # Always keep first and last frames if they exist
    protected_indices = []
    if len(current_indices) > 0:
        protected_indices.append(current_indices[0])
    if len(current_indices) > 1:
        protected_indices.append(current_indices[-1])
    
    removable_indices = [idx for idx in current_indices if idx not in protected_indices]
    
    # Calculate redundancy scores for removable frames
    redundancy_scores = []
    for idx in removable_indices:
        idx_pos = current_indices.index(idx)
        current_feature = frame_features[idx]
        
        # Calculate average similarity to other keyframes
        similarities = []
        for other_idx in current_indices:
            if other_idx != idx:
                other_feature = frame_features[other_idx]
                similarity = compute_clip_similarity(current_feature, other_feature)
                similarities.append(similarity)
        
        avg_similarity = np.mean(similarities) if similarities else 0
        redundancy_scores.append((avg_similarity, idx))
    
    # Sort by redundancy (highest first) and remove most redundant frames
    redundancy_scores.sort(reverse=True)
    indices_to_remove = [idx for _, idx in redundancy_scores[:n_to_remove]]
    
    final_indices = [idx for idx in current_indices if idx not in indices_to_remove]
    return final_indices

# ==================== K-MEANS CLUSTERING ====================
@time_function
def kmeans_init(data, k=30):
    """Initialize K-means centers using greedy approach."""
    if len(data) == 0:
        return np.array([]), np.array([])
    
    n = len(data)
    k = min(k, n)  # Ensure k doesn't exceed number of samples
    
    if n <= 5:
        return np.arange(n), data
    
    # Use K-means++ initialization for better initial centers
    centers = []
    indices = list(range(n))
    
    # Choose first center randomly
    first_idx = np.random.choice(indices)
    centers.append(data[first_idx])
    
    for _ in range(1, k):
        # Calculate distances to nearest center
        distances = np.array([min([np.linalg.norm(data[i] - c) for c in centers]) 
                              for i in range(n)])
        
        # Choose next center with probability proportional to squared distance
        probabilities = distances ** 2
        if probabilities.sum() > 0:
            probabilities = probabilities / probabilities.sum()
        else:
            probabilities = np.ones(n) / n
        next_idx = np.random.choice(indices, p=probabilities)
        centers.append(data[next_idx])
    
    # Assign points to nearest center
    centers_array = np.array(centers)
    distances = cdist(data, centers_array, metric='euclidean')
    labels = np.argmin(distances, axis=1)
    
    return labels, centers_array

def kmeans_silhouette(image_features, k=30):
    """
    Perform K-means clustering with silhouette score optimization.
    Simplified version using only CLIP features.
    """
    n_samples = len(image_features)
    
    if n_samples <= 1:
        return np.array([0]), np.array([image_features[0]]), 1, [0]
    
    image_features = np.array(image_features)
    
    # Adjust k based on number of samples
    k = min(k, max(5, n_samples // 2))
    
    # Initial clustering
    clusters, centers = kmeans_init(image_features, k)
    
    if len(centers) == 0:
        return np.array([0]), np.array([image_features[0]]), 1, [0]
    
    best_k = len(centers)
    best_clusters = clusters.copy()
    best_centers = centers.copy()
    best_avg_silhouette = -1
    
    # Try to optimize clustering by merging similar clusters
    max_iterations = min(k - 2, 5)
    
    for iteration in range(max_iterations):
        if len(centers) <= 2:
            break
        
        # Find closest cluster pair
        distances = cdist(centers, centers, metric='euclidean')
        np.fill_diagonal(distances, np.inf)
        min_idx = np.unravel_index(np.argmin(distances), distances.shape)
        merge_indices = tuple(sorted(min_idx))
        
        if merge_indices[0] == merge_indices[1]:
            break
        
        # Merge clusters using CLIP features
        merged_cluster, merged_sim, original_sim = clip_feature_similarity(
            image_features, clusters, merge_indices
        )
        
        # Update clusters
        clusters = merged_cluster
        unique_labels = np.unique(clusters)
        
        if len(unique_labels) < 2:
            break
        
        # Remap labels
        label_mapping = {old: new for new, old in enumerate(unique_labels)}
        clusters = np.array([label_mapping[label] for label in clusters])
        
        # Update centers
        new_centers = []
        for cluster_id in range(len(unique_labels)):
            cluster_mask = clusters == cluster_id
            cluster_samples = image_features[cluster_mask]
            if len(cluster_samples) > 0:
                # Use medoid as center
                cluster_mean = np.mean(cluster_samples, axis=0)
                distances_to_mean = np.linalg.norm(cluster_samples - cluster_mean, axis=1)
                closest_idx = np.argmin(distances_to_mean)
                new_centers.append(cluster_samples[closest_idx])
        
        centers = np.array(new_centers)
        
        # Calculate silhouette score
        if len(unique_labels) > 1:
            try:
                avg_silhouette = silhouette_score(image_features, clusters)
            except:
                avg_silhouette = -1
        else:
            avg_silhouette = -1
        
        # Update best if improved
        if avg_silhouette > best_avg_silhouette and merged_sim > original_sim:
            best_avg_silhouette = avg_silhouette
            best_k = len(unique_labels)
            best_clusters = clusters.copy()
            best_centers = centers.copy()
    
    # Find center indices
    center_indices = []
    for center in best_centers:
        distances = np.linalg.norm(image_features - center, axis=1)
        center_indices.append(np.argmin(distances))
    
    return best_clusters, best_centers, best_k, center_indices

# ==================== MAIN PROCESSING FUNCTIONS ====================
def process_scene_keyframe(frames, frame_features, min_keyframes=5, max_keyframes=40):
    """
    Extract keyframes from video scenes using CLIP features with min/max constraints.
    """
    frames = np.array(frames)
    frame_features = np.array(frame_features)
    
    if len(frames) == 0:
        return []
    
    if len(frames) <= min_keyframes:
        return list(range(len(frames)))
    
    try:
        # Use adaptive keyframe selection
        keyframe_indices = adaptive_keyframe_selection(
            frames, frame_features, min_keyframes, max_keyframes
        )
        
        if len(keyframe_indices) == 0:
            return [0]
        
        # Ensure valid indices
        keyframe_indices = np.array(keyframe_indices)
        valid_indices = keyframe_indices[keyframe_indices < len(frames)]
        
        if len(valid_indices) == 0:
            return [0]
        
        # Apply structural similarity filter only if we have excess keyframes
        if len(valid_indices) > max_keyframes:
            kmeans_frames = frames[valid_indices]
            final_indices = structural_similarity_filter(
                kmeans_frames, valid_indices, threshold=0.97
            )
            
            # If still too many, take the most diverse ones
            if len(final_indices) > max_keyframes:
                final_indices = reduce_keyframes(
                    frames, frame_features, final_indices, max_keyframes
                )
        else:
            final_indices = valid_indices.tolist()
        
        # Ensure we meet minimum requirement
        if len(final_indices) < min_keyframes:
            final_indices = ensure_minimum_keyframes(
                frames, frame_features, final_indices, min_keyframes
            )
        
        return sorted(final_indices)
        
    except Exception as e:
        logging.error(f"Error in keyframe processing: {e}")
        # Fallback: return evenly spaced frames within constraints
        n_frames = len(frames)
        if n_frames <= min_keyframes:
            return list(range(n_frames))
        else:
            step = max(1, n_frames // min(max_keyframes, n_frames))
            return list(range(0, n_frames, step))[:max_keyframes]

@time_function
def extract_clip_features(frames, clip_model, clip_processor, batch_size=8):
    """
    Extract CLIP features from frames.
    Simplified and optimized version.
    """
    if not frames:
        return np.array([])
    
    # Process frames
    processed_frames = []
    for frame in frames:
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
            
            # Ensure RGB
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
            
            pil_image = Image.fromarray(frame)
        elif isinstance(frame, Image.Image):
            pil_image = frame.convert('RGB')
        else:
            continue
        
        processed_frames.append(pil_image)
    
    if not processed_frames:
        return np.array([])
    
    # Extract features in batches
    device = next(clip_model.parameters()).device
    all_features = []
    
    for i in range(0, len(processed_frames), batch_size):
        batch = processed_frames[i:i+batch_size]
        
        try:
            # Process with CLIP
            inputs = clip_processor(images=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            with torch.no_grad():
                if hasattr(clip_model, 'get_image_features'):
                    features = clip_model.get_image_features(**inputs)
                elif hasattr(clip_model, 'encode_image'):
                    features = clip_model.encode_image(inputs['pixel_values'])
                else:
                    features = clip_model.vision_model(**inputs).pooler_output
            
            all_features.append(features.cpu().numpy())
            
        except Exception as e:
            logging.error(f"CLIP processing error: {e}")
            # Create dummy features
            all_features.append(np.random.randn(len(batch), 512))
        
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    return np.concatenate(all_features, axis=0) if all_features else np.array([])

@time_function
def keyframe_extraction(clip_model, clip_processor, segment_times_info, video_path, 
                       min_keyframes=5, max_keyframes=40):
    """
    Main function to extract keyframes from video segments with min/max constraints.
    """
    if not segment_times_info:
        return segment_times_info
    
    import os
    video_name = os.path.basename(video_path)
    print(f"🎬 Starting keyframe extraction for {video_name}")
    print(f"📊 Target keyframes per segment: {min_keyframes}-{max_keyframes}")
    
    video = None
    try:
        # Load video
        video = VideoFileClip(video_path)
        print(f"📹 Video loaded: {video.duration:.2f}s, {video.fps:.2f} fps")
        
        for seg_idx in tqdm(range(len(segment_times_info)), desc=f"Processing {video_name}"):
            segment_info = segment_times_info[seg_idx]
            
            if "frame_times" not in segment_info:
                continue
            
            frame_times = segment_info["frame_times"]
            if not frame_times:
                continue
            
            # Extract frames
            frames = []
            valid_times = []
            
            for frame_time in frame_times:
                try:
                    if 0 <= frame_time <= video.duration:
                        frame = video.get_frame(frame_time)
                        if frame is not None and frame.size > 0:
                            frames.append(frame)
                            valid_times.append(frame_time)
                except Exception as e:
                    logging.warning(f"Frame extraction error at {frame_time}: {e}")
            
            if not frames:
                segment_times_info[seg_idx]["frame_times"] = []
                segment_times_info[seg_idx]["keyframe_indices"] = []
                continue
            
            # Extract CLIP features
            frame_features = extract_clip_features(frames, clip_model, clip_processor)
            
            if len(frame_features) == 0:
                # Fallback to first frame
                segment_times_info[seg_idx]["frame_times"] = [valid_times[0]] if valid_times else []
                segment_times_info[seg_idx]["keyframe_indices"] = [0] if valid_times else []
                continue
            
            # Select keyframes with constraints
            chosen_indices = process_scene_keyframe(
                np.array(frames), frame_features, min_keyframes, max_keyframes
            )
            
            # Ensure indices are valid
            chosen_indices = [idx for idx in chosen_indices if 0 <= idx < len(valid_times)]
            if not chosen_indices:
                chosen_indices = [0]
            
            # Final constraint check
            if len(chosen_indices) < min_keyframes and len(valid_times) >= min_keyframes:
                # Add evenly spaced frames to meet minimum
                step = len(valid_times) // min_keyframes
                additional_indices = [i * step for i in range(min_keyframes)]
                chosen_indices = sorted(list(set(chosen_indices + additional_indices)))
            
            if len(chosen_indices) > max_keyframes:
                # Reduce to maximum by taking evenly spaced subset
                step = len(chosen_indices) // max_keyframes
                chosen_indices = [chosen_indices[i * step] for i in range(max_keyframes)]
            
            segment_times_info[seg_idx]["frame_times"] = [valid_times[i] for i in chosen_indices]
            segment_times_info[seg_idx]["keyframe_indices"] = chosen_indices
            
            print(f"📊 Segment {seg_idx}: {len(chosen_indices)}/{len(frames)} keyframes "
                  f"(target: {min_keyframes}-{max_keyframes})")
            
            # Cleanup
            del frames, frame_features
            gc.collect()
    
    except Exception as e:
        logging.error(f"Error processing video {video_path}: {e}")
    finally:
        if video:
            try:
                video.close()
            except:
                pass
    
    print(f"🎯 Keyframe extraction completed")
    return segment_times_info