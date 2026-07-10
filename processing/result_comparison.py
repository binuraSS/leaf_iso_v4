"""
Before/After comparison visualization for leaf isolation results with color analysis
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

def compare_results(original, isolated, mask, color_results=None, health_assessment=None):
    """
    Create a side-by-side comparison of original and isolated leaf with color analysis.
    
    Args:
        original: Original image (BGR)
        isolated: Isolated leaf (cropped or with transparency)
        mask: Binary mask
        color_results: Optional color analysis results
        health_assessment: Optional health assessment
        
    Returns:
        Comparison image with original, mask overlay, isolated result, and color analysis
    """
    # Get dimensions
    h, w = original.shape[:2]
    
    # Resize isolated to match original dimensions (if cropped)
    if isolated.shape[:2] != (h, w):
        isolated_resized = cv2.resize(isolated, (w, h))
    else:
        isolated_resized = isolated
    
    # Create mask overlay
    overlay = original.copy()
    # Create colored mask overlay (green)
    mask_colored = np.zeros_like(original)
    mask_colored[mask > 127] = (0, 255, 0)  # Green overlay
    overlay = cv2.addWeighted(overlay, 0.6, mask_colored, 0.4, 0)
    
    # Draw contour on overlay
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    
    # Create isolated with transparent background (black background for display)
    isolated_display = np.zeros_like(original)
    if len(isolated_resized.shape) == 3 and isolated_resized.shape[2] == 4:
        # Has alpha channel
        alpha = isolated_resized[:, :, 3] / 255.0
        for c in range(3):
            isolated_display[:, :, c] = (isolated_resized[:, :, c] * alpha + 
                                        isolated_display[:, :, c] * (1 - alpha))
    else:
        # No alpha, use mask
        isolated_display[mask > 127] = isolated_resized[mask > 127]
    
    # Create color analysis visualization
    color_panel = create_color_analysis_panel(color_results, health_assessment, w, h)
    
    # Create labels
    label_height = 40
    label_bg = np.zeros((label_height, w, 3), dtype=np.uint8)
    label_bg[:] = (50, 50, 50)  # Dark gray
    
    # Create panels
    panel_height = h + label_height
    panel_width = w
    
    # Create four panels (if color analysis available)
    panels = []
    titles = ["Original", "Mask Overlay", "Isolated Leaf"]
    images = [original, overlay, isolated_display]
    
    for img, title in zip(images, titles):
        panel = create_panel(img, title, w, h, panel_height, panel_width)
        panels.append(panel)
    
    # Add color analysis panel
    if color_panel is not None:
        panels.append(color_panel)
    
    # Concatenate horizontally
    comparison = np.hstack(panels)
    
    return comparison

def create_panel(img, title, w, h, panel_height, panel_width):
    """Create a single panel with image and label."""
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    panel[:panel_height, :panel_width] = 255  # White background
    
    # Place image
    if img.shape[:2] != (h, w):
        img_resized = cv2.resize(img, (w, h))
    else:
        img_resized = img
    panel[:h, :w] = img_resized
    
    # Add label
    cv2.rectangle(panel, (0, h), (w, panel_height), (50, 50, 50), -1)
    cv2.putText(panel, title, (10, h + 28), cv2.FONT_HERSHEY_SIMPLEX,
               0.7, (255, 255, 255), 2, cv2.LINE_AA)
    
    return panel

def create_color_analysis_panel(color_results, health_assessment, w, h):
    """
    Create a panel showing color analysis results.
    
    Args:
        color_results: Color analysis results dictionary
        health_assessment: Health assessment dictionary
        w: Width for the panel
        h: Height for the panel
        
    Returns:
        Panel image with color analysis visualization
    """
    if color_results is None or 'error' in color_results:
        # Create a placeholder panel
        panel_height = h + 40  # Add label height
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (50, 50, 50)  # Dark gray
        
        # Add text
        cv2.putText(panel, "Color Analysis", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, "No color data available", (10, 80), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (200, 200, 200), 1, cv2.LINE_AA)
        return panel
    
    # Create panel
    panel_height = h + 40
    panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)  # Dark background
    
    # Title
    cv2.putText(panel, "Color Analysis", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
               0.8, (255, 255, 255), 2, cv2.LINE_AA)
    
    y_pos = 60
    
    # Show analysis mode
    mode = color_results.get('analysis_mode', 'unknown').upper()
    cv2.putText(panel, f"Mode: {mode}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
               0.5, (200, 200, 200), 1, cv2.LINE_AA)
    y_pos += 25
    
    # Show statistics
    if 'statistics' in color_results:
        stats = color_results['statistics']
        mean = stats.get('mean', [0, 0, 0])
        std = stats.get('std', [0, 0, 0])
        
        mean_text = f"Mean RGB: [{mean[0]:.0f}, {mean[1]:.0f}, {mean[2]:.0f}]"
        cv2.putText(panel, mean_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                   0.5, (200, 200, 200), 1, cv2.LINE_AA)
        y_pos += 25
        
        std_text = f"Std RGB: [{std[0]:.0f}, {std[1]:.0f}, {std[2]:.0f}]"
        cv2.putText(panel, std_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                   0.5, (200, 200, 200), 1, cv2.LINE_AA)
        y_pos += 25
    
    # Show dominant colors as color swatches
    if 'dominant_colors' in color_results and color_results['dominant_colors']:
        cv2.putText(panel, "Dominant Colors:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                   0.5, (200, 200, 200), 1, cv2.LINE_AA)
        y_pos += 20
        
        # Draw color swatches
        swatch_width = 60
        swatch_height = 40
        x_start = 10
        max_swatches = min(5, len(color_results['dominant_colors']))
        
        for i in range(max_swatches):
            color = color_results['dominant_colors'][i]
            rgb = color['rgb'][:3]
            pct = color['percentage']
            
            x = x_start + i * (swatch_width + 10)
            
            # Draw color swatch
            cv2.rectangle(panel, (x, y_pos), (x + swatch_width, y_pos + swatch_height), 
                         tuple(rgb), -1)
            cv2.rectangle(panel, (x, y_pos), (x + swatch_width, y_pos + swatch_height), 
                         (255, 255, 255), 1)
            
            # Draw percentage
            cv2.putText(panel, f"{pct:.1f}%", (x + 5, y_pos + swatch_height + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        
        y_pos += swatch_height + 30
    
    # Show ratios
    if 'ratios' in color_results:
        ratios = color_results['ratios']
        ratio_texts = [
            f"G/R: {ratios.get('green_red_ratio', 0):.2f}",
            f"Chlorophyll: {ratios.get('chlorophyll_index', 0):.2f}",
            f"Uniformity: {color_results.get('color_uniformity', 0)*100:.1f}%"
        ]
        
        for text in ratio_texts:
            cv2.putText(panel, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, (200, 200, 200), 1, cv2.LINE_AA)
            y_pos += 25
    
    # Show health assessment
    if health_assessment and 'category' in health_assessment:
        y_pos += 5
        cv2.line(panel, (10, y_pos), (w - 10, y_pos), (100, 100, 100), 1)
        y_pos += 15
        
        health_score = health_assessment.get('health_score', 0)
        category = health_assessment.get('category', 'Unknown')
        
        # Color based on health
        if health_score > 75:
            color = (0, 255, 0)  # Green
        elif health_score > 50:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        health_text = f"Health: {category} ({health_score:.1f}/100)"
        cv2.putText(panel, health_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, color, 2, cv2.LINE_AA)
        y_pos += 25
        
        # Show indicators
        if 'indicators' in health_assessment:
            indicators = health_assessment['indicators']
            for key, value in indicators.items():
                key_pretty = key.replace('_', ' ').title()
                cv2.putText(panel, f"{key_pretty}: {value}", (15, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
                y_pos += 20
        
        # Show recommendations
        if 'recommendations' in health_assessment and health_assessment['recommendations']:
            y_pos += 5
            cv2.putText(panel, "Recommendations:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, (255, 200, 100), 1, cv2.LINE_AA)
            y_pos += 20
            for rec in health_assessment['recommendations'][:2]:  # Max 2 recommendations
                cv2.putText(panel, f"• {rec}", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                           0.4, (200, 200, 200), 1, cv2.LINE_AA)
                y_pos += 20
    
    # Add label at bottom
    cv2.rectangle(panel, (0, panel_height - 40), (w, panel_height), (50, 50, 50), -1)
    cv2.putText(panel, "Color Analysis", (10, panel_height - 12), cv2.FONT_HERSHEY_SIMPLEX,
               0.7, (255, 255, 255), 2, cv2.LINE_AA)
    
    return panel

def show_before_after(original, isolated, mask, quality_score=None, 
                     color_results=None, health_assessment=None):
    """
    Display before/after comparison with quality score and color analysis.
    
    Args:
        original: Original image
        isolated: Isolated leaf
        mask: Binary mask
        quality_score: Optional quality score to display
        color_results: Optional color analysis results
        health_assessment: Optional health assessment
    """
    try:
        comparison = compare_results(original, isolated, mask, color_results, health_assessment)
        
        # Add quality score if provided
        if quality_score is not None:
            # Convert quality score to percentage
            score_pct = quality_score * 100
            grade = "A" if score_pct >= 85 else "B" if score_pct >= 70 else "C" if score_pct >= 55 else "D" if score_pct >= 40 else "F"
            label = "Excellent" if score_pct >= 85 else "Good" if score_pct >= 70 else "Fair" if score_pct >= 55 else "Poor" if score_pct >= 40 else "Failed"
            
            text = f"Quality: {label} ({score_pct:.1f}%) - Grade: {grade}"
            cv2.putText(comparison, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0) if score_pct >= 70 else (0, 165, 255) if score_pct >= 40 else (0, 0, 255),
                       2, cv2.LINE_AA)
        
        # Resize for display if too large
        max_height = 900
        max_width = 2000
        h, w = comparison.shape[:2]
        
        if h > max_height or w > max_width:
            scale = min(max_height / h, max_width / w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            comparison = cv2.resize(comparison, (new_w, new_h))
        
        window_name = "Leaf Analysis - Before/After with Color Analysis"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, comparison)
        cv2.resizeWindow(window_name, comparison.shape[1], comparison.shape[0])
        
        logger.info("\n" + "="*50)
        logger.info("BEFORE/AFTER COMPARISON WITH COLOR ANALYSIS")
        logger.info("="*50)
        logger.info("Press any key to close the comparison window...")
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)
        
    except Exception as e:
        logger.error(f"Error displaying comparison: {e}")
        # Fallback: show just the isolated leaf
        cv2.imshow("Isolated Leaf", isolated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()