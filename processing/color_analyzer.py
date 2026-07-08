"""
Hybrid Color Analysis for Leaf Isolation Pipeline
Combines fast statistical analysis with adaptive K-Means clustering
Phase 3: Production Readiness
"""

import numpy as np
import cv2
from collections import Counter
import time
from typing import Dict, Any, Optional, Tuple, List
import logging

# Try importing sklearn, fallback if not available
try:
    from sklearn.cluster import MiniBatchKMeans, KMeans
    from sklearn.metrics import silhouette_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    MiniBatchKMeans = None
    KMeans = None
    silhouette_score = None

logger = logging.getLogger(__name__)

class HybridColorAnalyzer:
    """
    Efficient color analysis with hybrid approach:
    1. Always: Fast statistical features (mean, std, hist, ratios)
    2. Adaptive: K-Means only when needed (based on color complexity)
    3. Smart sampling for speed
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize color analyzer with configuration.
        
        Args:
            config: Configuration dictionary with color analysis settings
        """
        self.config = config or {}
        
        # Default settings
        self.settings = {
            'mode': 'hybrid',  # 'fast', 'hybrid', 'detailed'
            'sample_ratio': 0.15,  # 15% sampling for hybrid mode
            'min_pixels_for_clustering': 500,  # Minimum pixels needed
            'max_clusters': 7,
            'min_clusters': 3,
            'adaptive_clustering': True,
            'color_space': 'RGB',  # 'RGB', 'HSV', 'LAB'
            'cache_results': True,
            'use_minibatch': True,
            'batch_size': 500,
            'random_state': 42
        }
        
        # Update with user config
        if config and 'COLOR_ANALYSIS' in config:
            self.settings.update(config['COLOR_ANALYSIS'])
        
        # Cache for repeated images
        self.cache = {}
        
        # Check sklearn availability
        if not SKLEARN_AVAILABLE and self.settings['mode'] != 'fast':
            logger.warning("scikit-learn not available. Falling back to fast mode.")
            self.settings['mode'] = 'fast'
        
        logger.info(f"HybridColorAnalyzer initialized with mode: {self.settings['mode']}")
    
    def analyze(self, image: np.ndarray, mask: np.ndarray, 
               return_visualization: bool = False) -> Dict[str, Any]:
        """
        Main entry point for color analysis.
        
        Args:
            image: Input image (BGR format from OpenCV)
            mask: Binary mask of leaf
            return_visualization: Generate visualization images
            
        Returns:
            Dictionary with color analysis results
        """
        start_time = time.time()
        
        # Input validation
        if image is None or mask is None:
            return {'error': 'Invalid input: image or mask is None'}
        
        if np.sum(mask) < 100:
            return {'error': 'Mask too small for color analysis'}
        
        # Check cache
        cache_key = self._get_cache_key(image, mask)
        if self.settings['cache_results'] and cache_key in self.cache:
            logger.info("Returning cached color analysis")
            return self.cache[cache_key]
        
        try:
            # Step 1: Extract leaf pixels
            leaf_pixels = self._extract_leaf_pixels(image, mask)
            n_pixels = len(leaf_pixels)
            
            if n_pixels == 0:
                return {'error': 'No leaf pixels found'}
            
            # Step 2: Choose analysis mode based on settings
            if n_pixels < self.settings['min_pixels_for_clustering']:
                logger.warning(f"Only {n_pixels} pixels found, using fast mode")
                results = self._fast_analysis(leaf_pixels)
                results['analysis_mode'] = 'fast_fallback'
            elif self.settings['mode'] == 'fast' or not SKLEARN_AVAILABLE:
                results = self._fast_analysis(leaf_pixels)
                results['analysis_mode'] = 'fast'
            elif self.settings['mode'] == 'detailed':
                results = self._detailed_analysis(leaf_pixels)
                results['analysis_mode'] = 'detailed'
            else:  # 'hybrid' (default)
                results = self._hybrid_analysis(leaf_pixels)
                results['analysis_mode'] = 'hybrid'
            
            # Step 3: Add common metadata
            results.update({
                'total_pixels': n_pixels,
                'samples_used': results.get('samples_used', n_pixels),
                'analysis_time_ms': (time.time() - start_time) * 1000,
                'timestamp': time.time()
            })
            
            # Step 4: Generate visualizations if requested
            if return_visualization:
                results['visualizations'] = self._generate_visualizations(
                    image, mask, results
                )
            
            # Step 5: Cache results
            if self.settings['cache_results']:
                self.cache[cache_key] = results
            
            logger.info(f"Color analysis complete in {results['analysis_time_ms']:.2f}ms")
            return results
            
        except Exception as e:
            logger.error(f"Color analysis failed: {str(e)}")
            return {'error': str(e)}
    
    def _extract_leaf_pixels(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extract pixels within mask and convert to target color space."""
        # Ensure mask is binary
        mask_binary = (mask > 127).astype(np.uint8)
        
        # Extract pixels
        if len(image.shape) == 3:
            pixels = image[mask_binary > 0]
        else:
            # Grayscale image, convert to RGB
            pixels = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)[mask_binary > 0]
        
        # Convert color space if needed
        if self.settings['color_space'] == 'HSV':
            # Convert from BGR to HSV
            hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            pixels = hsv_image[mask_binary > 0]
        elif self.settings['color_space'] == 'LAB':
            # Convert from BGR to LAB
            lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            pixels = lab_image[mask_binary > 0]
        # For RGB, keep as is (BGR from OpenCV is fine)
        
        return pixels
    
    def _fast_analysis(self, pixels: np.ndarray) -> Dict[str, Any]:
        """
        Fast analysis: statistics only, no clustering.
        Used for simple cases or when speed is critical.
        """
        if len(pixels) == 0:
            return {'error': 'No pixels to analyze'}
        
        # Sample pixels for speed
        sampled_pixels = self._sample_pixels(pixels, ratio=0.1)
        
        # Compute statistics
        stats = self._compute_statistics(sampled_pixels)
        
        # Compute color ratios (leaf health indicators)
        ratios = self._compute_ratios(stats['mean'])
        
        return {
            'statistics': stats,
            'ratios': ratios,
            'dominant_colors': [],  # No clustering in fast mode
            'samples_used': len(sampled_pixels)
        }
    
    def _hybrid_analysis(self, pixels: np.ndarray) -> Dict[str, Any]:
        """
        Hybrid analysis: statistics + adaptive clustering.
        This is the recommended default mode.
        """
        if len(pixels) == 0:
            return {'error': 'No pixels to analyze'}
        
        # Step 1: Always compute statistics (fast)
        sampled_pixels = self._sample_pixels(pixels, ratio=self.settings['sample_ratio'])
        stats = self._compute_statistics(sampled_pixels)
        ratios = self._compute_ratios(stats['mean'])
        
        # Step 2: Determine if clustering is needed
        needs_clustering = self._needs_clustering(stats, len(pixels))
        
        if not needs_clustering:
            logger.info("Skipping clustering - image is uniform enough")
            return {
                'statistics': stats,
                'ratios': ratios,
                'dominant_colors': [],
                'samples_used': len(sampled_pixels),
                'color_uniformity': self._calculate_uniformity(stats)
            }
        
        # Step 3: Determine optimal number of clusters
        n_clusters = self._determine_optimal_clusters(sampled_pixels)
        
        # Step 4: Perform clustering
        try:
            dominant_colors, cluster_stats = self._perform_clustering(
                sampled_pixels, n_clusters
            )
        except Exception as e:
            logger.warning(f"Clustering failed: {e}, using stats only")
            return {
                'statistics': stats,
                'ratios': ratios,
                'dominant_colors': [],
                'samples_used': len(sampled_pixels),
                'clustering_error': str(e),
                'color_uniformity': self._calculate_uniformity(stats)
            }
        
        # Step 5: Combine results
        return {
            'statistics': stats,
            'ratios': ratios,
            'dominant_colors': dominant_colors,
            'cluster_stats': cluster_stats,
            'n_clusters': n_clusters,
            'samples_used': len(sampled_pixels),
            'color_uniformity': self._calculate_uniformity(stats)
        }
    
    def _detailed_analysis(self, pixels: np.ndarray) -> Dict[str, Any]:
        """
        Detailed analysis: full statistics + detailed clustering.
        Used when maximum accuracy is needed.
        """
        if len(pixels) == 0:
            return {'error': 'No pixels to analyze'}
        
        # Use larger sample or all pixels
        if len(pixels) > 10000:
            sampled_pixels = self._sample_pixels(pixels, ratio=0.3)
        else:
            sampled_pixels = pixels
        
        # Comprehensive statistics
        stats = self._compute_statistics(sampled_pixels, detailed=True)
        ratios = self._compute_ratios(stats['mean'])
        
        # Multiple clustering approaches for validation
        results = []
        for n_clusters in range(self.settings['min_clusters'], 
                               min(self.settings['max_clusters'] + 1, 7)):
            try:
                dominant, cluster_stats = self._perform_clustering(
                    sampled_pixels, n_clusters
                )
                results.append({
                    'n_clusters': n_clusters,
                    'dominant_colors': dominant,
                    'cluster_stats': cluster_stats
                })
            except Exception as e:
                logger.debug(f"Clustering with {n_clusters} clusters failed: {e}")
                continue
        
        # Select best clustering based on silhouette score
        best_clustering = None
        if results:
            best_clustering = max(results, key=lambda x: x['cluster_stats'].get('silhouette_score', 0))
        else:
            # Fallback to simple clustering
            try:
                dominant, cluster_stats = self._perform_clustering(sampled_pixels, 5)
                best_clustering = {
                    'n_clusters': 5,
                    'dominant_colors': dominant,
                    'cluster_stats': cluster_stats
                }
            except:
                best_clustering = {'dominant_colors': [], 'cluster_stats': {}}
        
        return {
            'statistics': stats,
            'ratios': ratios,
            'best_clustering': best_clustering,
            'all_clusterings': results,
            'dominant_colors': best_clustering.get('dominant_colors', []),
            'samples_used': len(sampled_pixels),
            'color_uniformity': self._calculate_uniformity(stats)
        }
    
    def _sample_pixels(self, pixels: np.ndarray, ratio: float) -> np.ndarray:
        """Sample pixels randomly for efficiency."""
        if ratio >= 1.0 or len(pixels) <= 1000:
            return pixels
        
        n_samples = max(100, int(len(pixels) * ratio))
        indices = np.random.choice(len(pixels), n_samples, replace=False)
        return pixels[indices]
    
    def _compute_statistics(self, pixels: np.ndarray, detailed: bool = False) -> Dict[str, Any]:
        """Compute color statistics."""
        if len(pixels) == 0:
            return {}
        
        stats = {
            'mean': np.mean(pixels, axis=0).tolist(),
            'std': np.std(pixels, axis=0).tolist(),
            'min': np.min(pixels, axis=0).tolist(),
            'max': np.max(pixels, axis=0).tolist(),
            'median': np.median(pixels, axis=0).tolist()
        }
        
        if detailed:
            # Additional detailed statistics
            stats.update({
                'percentiles': {
                    '25': np.percentile(pixels, 25, axis=0).tolist(),
                    '50': np.percentile(pixels, 50, axis=0).tolist(),
                    '75': np.percentile(pixels, 75, axis=0).tolist()
                },
                'variance': np.var(pixels, axis=0).tolist()
            })
            
            # Try to compute skewness and kurtosis if scipy is available
            try:
                from scipy.stats import skew, kurtosis
                stats['skewness'] = skew(pixels, axis=0).tolist()
                stats['kurtosis'] = kurtosis(pixels, axis=0).tolist()
            except ImportError:
                pass
        
        return stats
    
    def _compute_ratios(self, mean_colors: List[float]) -> Dict[str, float]:
        """Compute color ratios for health indicators."""
        # Assuming RGB/BGR order
        r, g, b = mean_colors[0], mean_colors[1], mean_colors[2]
        
        return {
            'green_red_ratio': g / (r + 1),  # Higher = greener
            'green_blue_ratio': g / (b + 1),  # Higher = more green
            'red_blue_ratio': r / (b + 1),
            'chlorophyll_index': g / ((r + b) / 2 + 1),  # Green dominance
            'color_saturation': np.std([r, g, b]) / (np.mean([r, g, b]) + 1)
        }
    
    def _needs_clustering(self, stats: Dict[str, Any], n_pixels: int) -> bool:
        """Determine if clustering is needed based on color variance."""
        if not self.settings['adaptive_clustering']:
            return True
        
        # Check if image has enough pixels
        if n_pixels < self.settings['min_pixels_for_clustering']:
            return False
        
        # Check color variance (using standard deviation)
        if 'std' in stats:
            std_mean = np.mean(stats['std'])
            if std_mean < 20:  # Very uniform
                return False
        
        # Check color range
        if 'min' in stats and 'max' in stats:
            color_range = np.array(stats['max']) - np.array(stats['min'])
            if np.mean(color_range) < 30:  # Limited color range
                return False
        
        return True
    
    def _determine_optimal_clusters(self, pixels: np.ndarray) -> int:
        """Determine optimal number of clusters using elbow method."""
        if not SKLEARN_AVAILABLE or len(pixels) < 500:
            return 3
        
        # Try different cluster counts
        inertias = []
        max_clusters = min(self.settings['max_clusters'], len(pixels) // 100 + 2)
        min_clusters = self.settings['min_clusters']
        
        for k in range(min_clusters, max_clusters + 1):
            try:
                km = MiniBatchKMeans(
                    n_clusters=k, 
                    batch_size=self.settings['batch_size'],
                    random_state=self.settings['random_state'],
                    n_init=3
                )
                km.fit(pixels)
                inertias.append(km.inertia_)
            except:
                continue
        
        # Find elbow point
        if len(inertias) > 2:
            # Calculate rate of decrease
            decreases = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]
            # Find where decrease slows down
            if decreases and max(decreases) > 0:
                elbow_idx = np.argmin(decreases) + min_clusters
                return min(elbow_idx, self.settings['max_clusters'])
        
        # Default: middle of range
        return (min_clusters + max_clusters) // 2
    
    def _perform_clustering(self, pixels: np.ndarray, n_clusters: int) -> Tuple[List[Dict], Dict]:
        """Perform clustering and extract dominant colors."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for clustering")
        
        if self.settings['use_minibatch']:
            kmeans = MiniBatchKMeans(
                n_clusters=n_clusters,
                batch_size=self.settings['batch_size'],
                random_state=self.settings['random_state'],
                n_init=3
            )
        else:
            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.settings['random_state'],
                n_init=5
            )
        
        # Fit and predict
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        
        # Count pixels per cluster
        counts = np.bincount(labels)
        percentages = (counts / len(pixels)) * 100
        
        # Create dominant colors list
        dominant_colors = []
        for i, (center, pct) in enumerate(zip(centers, percentages)):
            # Convert to list of ints
            color = center.astype(int).tolist()
            
            # Get hex color
            hex_color = '#{:02x}{:02x}{:02x}'.format(*color[:3])
            
            dominant_colors.append({
                'cluster_id': i,
                'rgb': color,
                'hex': hex_color,
                'percentage': float(pct),
                'pixel_count': int(counts[i])
            })
        
        # Sort by percentage
        dominant_colors.sort(key=lambda x: x['percentage'], reverse=True)
        
        # Compute cluster statistics
        cluster_stats = {
            'cluster_count': n_clusters,
            'inertia': float(kmeans.inertia_)
        }
        
        # Add silhouette score if possible
        try:
            if len(set(labels)) > 1 and len(pixels) > 10:
                score = silhouette_score(pixels, labels, sample_size=min(5000, len(pixels)))
                cluster_stats['silhouette_score'] = float(score)
            else:
                cluster_stats['silhouette_score'] = 0.0
        except:
            cluster_stats['silhouette_score'] = 0.0
        
        return dominant_colors, cluster_stats
    
    def _calculate_uniformity(self, stats: Dict[str, Any]) -> float:
        """Calculate color uniformity score (0-1)."""
        if 'std' not in stats:
            return 0.5
        
        # Lower standard deviation = more uniform
        std_mean = np.mean(stats['std'])
        max_std = 127.5  # Max possible std for 0-255
        uniformity = 1.0 - min(1.0, std_mean / max_std)
        return max(0, min(1, uniformity))
    
    def _get_cache_key(self, image: np.ndarray, mask: np.ndarray) -> str:
        """Generate cache key from image and mask."""
        import hashlib
        # Use image hash + mask hash
        img_hash = hashlib.md5(image.tobytes()).hexdigest()[:8]
        mask_hash = hashlib.md5(mask.tobytes()).hexdigest()[:8]
        return f"{img_hash}_{mask_hash}"
    
    def _generate_visualizations(self, image: np.ndarray, mask: np.ndarray, 
                                 results: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Generate visualization images."""
        visualizations = {}
        
        # Create color palette visualization
        if 'dominant_colors' in results and results['dominant_colors']:
            visualizations['color_palette'] = self._create_color_palette(
                results['dominant_colors']
            )
        
        return visualizations
    
    def _create_color_palette(self, dominant_colors: List[Dict]) -> np.ndarray:
        """Create a color palette image from dominant colors."""
        palette_height = 200
        palette_width = 1000
        palette = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)
        
        x_pos = 0
        for color in dominant_colors:
            width = int((color['percentage'] / 100) * palette_width)
            if width > 0:
                rgb = color['rgb'][:3]
                palette[:, x_pos:x_pos+width] = rgb
                x_pos += width
        
        return palette
    
    def get_health_assessment(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate health assessment based on color analysis.
        """
        if 'error' in results:
            return {'error': 'No valid results for health assessment'}
        
        ratios = results.get('ratios', {})
        stats = results.get('statistics', {})
        uniformity = results.get('color_uniformity', 0)
        
        # Health indicators
        chlor_score = ratios.get('chlorophyll_index', 1.0)
        g_r_ratio = ratios.get('green_red_ratio', 1.0)
        saturation = ratios.get('color_saturation', 0.5)
        
        # Normalize scores (0-100)
        health_score = 0
        health_score += min(100, chlor_score * 20) * 0.4
        health_score += min(100, g_r_ratio * 15) * 0.3
        health_score += min(100, saturation * 30) * 0.15
        health_score += uniformity * 100 * 0.15
        
        # Determine health category
        if health_score > 75:
            category = 'Excellent'
        elif health_score > 60:
            category = 'Good'
        elif health_score > 40:
            category = 'Fair'
        else:
            category = 'Poor'
        
        return {
            'health_score': float(health_score),
            'category': category,
            'indicators': {
                'chlorophyll_level': 'High' if chlor_score > 3 else 'Medium' if chlor_score > 1.5 else 'Low',
                'greenness': 'High' if g_r_ratio > 2 else 'Medium' if g_r_ratio > 1 else 'Low',
                'color_uniformity': f"{uniformity*100:.1f}%",
                'color_saturation': f"{saturation*100:.1f}%"
            },
            'recommendations': self._get_recommendations(health_score, ratios)
        }
    
    def _get_recommendations(self, health_score: float, ratios: Dict) -> List[str]:
        """Generate recommendations based on health assessment."""
        recommendations = []
        
        if health_score < 40:
            recommendations.append("Leaf shows signs of stress - check for disease or nutrient deficiency")
        
        if ratios.get('green_red_ratio', 1) < 1.5:
            recommendations.append("Low green-to-red ratio - possible chlorophyll deficiency or stress")
        
        if ratios.get('chlorophyll_index', 1) < 2:
            recommendations.append("Low chlorophyll index - consider nitrogen assessment")
        
        if health_score > 70 and ratios.get('green_red_ratio', 0) > 2:
            recommendations.append("Healthy leaf with good chlorophyll content - no action needed")
        
        return recommendations
    
    def clear_cache(self):
        """Clear the analysis cache."""
        self.cache.clear()
        logger.info("Color analysis cache cleared")


# Helper function for easy integration
def analyze_leaf_color(image: np.ndarray, mask: np.ndarray, 
                       mode: str = 'hybrid', config: Optional[Dict] = None) -> Dict:
    """
    Convenience function for color analysis.
    
    Args:
        image: Input image (BGR)
        mask: Binary mask
        mode: 'fast', 'hybrid', or 'detailed'
        config: Optional configuration
        
    Returns:
        Color analysis results
    """
    analyzer = HybridColorAnalyzer(config)
    if config:
        analyzer.settings['mode'] = mode
    return analyzer.analyze(image, mask)