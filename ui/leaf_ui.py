"""
Enhanced UI Module for Leaf Isolation Pipeline
Shows all processing phases, mask levels, and color analysis
"""

import cv2
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)

class LeafUI:
    """Professional UI for displaying leaf analysis results with all phases."""
    
    # Color themes
    THEMES = {
        'dark': {
            'name': 'Dark',
            'bg': (35, 35, 35),
            'panel_bg': (45, 45, 45),
            'header_bg': (55, 55, 65),
            'card_bg': (50, 50, 55),
            'text': (255, 255, 255),
            'text_secondary': (200, 200, 200),
            'text_muted': (150, 150, 150),
            'border': (70, 70, 70),
            'border_light': (100, 100, 100),
            'success': (0, 220, 0),
            'warning': (0, 220, 220),
            'danger': (0, 0, 220),
            'info': (220, 180, 50),
            'accent': (100, 180, 255),
            'shadow': (20, 20, 20)
        },
        'light': {
            'name': 'Light',
            'bg': (245, 245, 245),
            'panel_bg': (235, 235, 235),
            'header_bg': (225, 225, 225),
            'card_bg': (240, 240, 240),
            'text': (0, 0, 0),
            'text_secondary': (50, 50, 50),
            'text_muted': (100, 100, 100),
            'border': (200, 200, 200),
            'border_light': (180, 180, 180),
            'success': (0, 180, 0),
            'warning': (0, 180, 180),
            'danger': (0, 0, 180),
            'info': (180, 130, 30),
            'accent': (80, 130, 255),
            'shadow': (200, 200, 200)
        },
        'nature': {
            'name': 'Nature',
            'bg': (30, 45, 30),
            'panel_bg': (40, 60, 40),
            'header_bg': (50, 75, 50),
            'card_bg': (45, 65, 45),
            'text': (240, 255, 240),
            'text_secondary': (200, 220, 200),
            'text_muted': (160, 180, 160),
            'border': (60, 90, 60),
            'border_light': (80, 110, 80),
            'success': (80, 255, 80),
            'warning': (80, 255, 255),
            'danger': (80, 80, 255),
            'info': (255, 220, 80),
            'accent': (100, 200, 100),
            'shadow': (20, 35, 20)
        }
    }
    
    def __init__(self, theme='dark', show_legend=True, show_controls=True):
        """Initialize UI with theme and display options."""
        self.theme_name = theme
        self.theme = self.THEMES.get(theme, self.THEMES['dark'])
        self.show_legend = show_legend
        self.show_controls = show_controls
        
        # Fonts
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_small = cv2.FONT_HERSHEY_SIMPLEX
        self.font_large = cv2.FONT_HERSHEY_DUPLEX
        
        # Constants
        self.TITLE_HEIGHT = 28  # Fixed title bar height
        
        # Window state
        self.window_name = "🌿 Leaf Analysis Dashboard"
        self.screenshot_count = 0
        
        logger.info(f"LeafUI initialized with '{theme}' theme")
    
    def create_dashboard(self, original, isolated, mask, 
                        quality_score=None, color_results=None, 
                        health_assessment=None, processing_time=None,
                        phase_results=None, mask_levels=None,
                        metadata: Optional[Dict] = None) -> np.ndarray:
        """
        Create the main dashboard view with all phases and mask levels.
        """
        # Resize for consistent display
        h, w = original.shape[:2]
        target_h = 400  # Fixed height for all panels (without title bar)
        
        # Calculate scale
        scale = target_h / h
        target_w = int(w * scale)
        
        # Resize images
        original_resized = cv2.resize(original, (target_w, target_h))
        isolated_resized = cv2.resize(isolated, (target_w, target_h))
        mask_resized = cv2.resize(mask, (target_w, target_h))
        
        # All panels will have the same dimensions: height = target_h + TITLE_HEIGHT
        panel_height = target_h + self.TITLE_HEIGHT
        panel_width = target_w
        
        # Create all panels with consistent dimensions
        overlay_panel = self._create_overlay_panel(
            original_resized, mask_resized, 
            "Original + Mask", quality_score,
            panel_height, panel_width
        )
        
        isolated_panel = self._create_isolated_panel(
            isolated_resized, mask_resized,
            "Isolated Leaf", quality_score,
            panel_height, panel_width
        )
        
        phase_panel = self._create_phase_panel(
            phase_results, panel_height, panel_width
        )
        
        mask_panel = self._create_mask_levels_panel(
            mask_levels, panel_height, panel_width
        )
        
        color_panel = self._create_color_panel(
            color_results, health_assessment,
            panel_height, panel_width
        )
        
        # All panels now have the same dimensions, stack them
        panels = [overlay_panel, isolated_panel, phase_panel, mask_panel, color_panel]
        
        # Arrange panels in rows (max 3 per row)
        if len(panels) <= 3:
            main_panels = np.hstack(panels[:len(panels)])
        else:
            # Split into two rows
            row1 = np.hstack(panels[:3])
            row2 = np.hstack(panels[3:])
            
            # Make sure rows have same width
            if row1.shape[1] > row2.shape[1]:
                padding = np.zeros((row2.shape[0], row1.shape[1] - row2.shape[1], 3), dtype=np.uint8)
                padding[:] = self.theme['bg']
                row2 = np.hstack([row2, padding])
            elif row2.shape[1] > row1.shape[1]:
                padding = np.zeros((row1.shape[0], row2.shape[1] - row1.shape[1], 3), dtype=np.uint8)
                padding[:] = self.theme['bg']
                row1 = np.hstack([row1, padding])
            
            main_panels = np.vstack([row1, 
                                    np.zeros((5, row1.shape[1], 3), dtype=np.uint8),
                                    row2])
        
        # Create info bar
        info_bar = self._create_info_bar(
            original, quality_score, color_results,
            health_assessment, processing_time, metadata
        )
        
        # Create legend
        legend = self._create_legend() if self.show_legend else None
        
        # Combine everything
        final_display = self._assemble_dashboard(main_panels, info_bar, legend)
        
        return final_display
    
    def _create_panel_base(self, height, width):
        """Create a base panel with background and border."""
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:] = self.theme['panel_bg']
        cv2.rectangle(panel, (2, 2), (width-3, height-3), self.theme['border'], 1)
        return panel
    
    def _add_title_bar_to_panel(self, panel, title, quality_score=None):
        """
        Add title bar to an existing panel.
        Returns a new panel with title bar added at the top.
        """
        h, w = panel.shape[:2]
        
        # Create title bar
        title_bar = np.zeros((self.TITLE_HEIGHT, w, 3), dtype=np.uint8)
        title_bar[:] = self.theme['header_bg']
        
        # Title
        cv2.putText(title_bar, title, (8, 18), 
                   self.font, 0.45, self.theme['text'], 1)
        
        # Quality indicator
        if quality_score is not None:
            score_pct = quality_score * 100
            if score_pct >= 70:
                indicator = "✅ Good"
                color = self.theme['success']
            elif score_pct >= 40:
                indicator = "⚠️ Fair"
                color = self.theme['warning']
            else:
                indicator = "❌ Poor"
                color = self.theme['danger']
            
            text = f"{indicator} ({score_pct:.0f}%)"
            text_size = cv2.getTextSize(text, self.font, 0.32, 1)[0]
            x_pos = w - text_size[0] - 8
            
            cv2.putText(title_bar, text, (x_pos, 18), 
                       self.font, 0.32, color, 1)
        
        # Stack title bar on top of panel
        return np.vstack([title_bar, panel])
    
    def _create_overlay_panel(self, image, mask, title, quality_score, height, width):
        """Create panel with original image and mask overlay."""
        # Create base panel
        panel = np.zeros((height - self.TITLE_HEIGHT, width, 3), dtype=np.uint8)
        panel[:] = self.theme['panel_bg']
        
        # Resize and place image
        img_resized = cv2.resize(image, (width, height - self.TITLE_HEIGHT))
        mask_resized = cv2.resize(mask, (width, height - self.TITLE_HEIGHT))
        
        # Create overlay
        overlay = img_resized.copy()
        overlay[mask_resized > 127] = (0, 200, 0)
        panel = cv2.addWeighted(img_resized, 0.7, overlay, 0.3, 0)
        
        # Draw contour
        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (0, 255, 0), 2)
        
        # Add title bar
        panel = self._add_title_bar_to_panel(panel, title, quality_score)
        
        return panel
    
    def _create_isolated_panel(self, image, mask, title, quality_score, height, width):
        """Create panel with isolated leaf on transparent background."""
        # Create base panel
        panel = np.zeros((height - self.TITLE_HEIGHT, width, 3), dtype=np.uint8)
        panel[:] = self.theme['panel_bg']
        
        # Resize
        img_resized = cv2.resize(image, (width, height - self.TITLE_HEIGHT))
        mask_resized = cv2.resize(mask, (width, height - self.TITLE_HEIGHT))
        
        # Isolate leaf
        panel[mask_resized > 127] = img_resized[mask_resized > 127]
        
        # Add subtle glow effect
        kernel = np.ones((5, 5), np.uint8)
        mask_dilated = cv2.dilate(mask_resized, kernel, iterations=1)
        glow = np.zeros_like(panel)
        glow[mask_dilated > 127] = (50, 50, 50)
        glow = cv2.GaussianBlur(glow, (15, 15), 0)
        panel = cv2.addWeighted(panel, 1, glow, 0.3, 0)
        
        # Add title bar
        panel = self._add_title_bar_to_panel(panel, title, quality_score)
        
        return panel
    
    def _create_phase_panel(self, phase_results, height, width):
        """Create panel showing processing phases."""
        panel = self._create_panel_base(height - self.TITLE_HEIGHT, width)
        
        y_pos = 30
        x_pos = 15
        line_height = 20
        
        # Header
        self._draw_text_with_icon(panel, "⚙️ Processing Phases", (x_pos, y_pos),
                                 self.font_large, 0.6, self.theme['accent'], 2)
        y_pos += 28
        
        if phase_results:
            phases = [
                ("YOLO Detection", phase_results.get('yolo_status', 'Unknown')),
                ("SAM Segmentation", phase_results.get('sam_status', 'Unknown')),
                ("Mask Extraction", phase_results.get('mask_status', 'Unknown')),
                ("Edge Enhancement", phase_results.get('edge_status', 'Unknown')),
                ("Refinement", phase_results.get('refinement_status', 'Unknown'))
            ]
            
            for phase_name, status in phases:
                # Status color
                if status in ['Success', 'Completed', 'Applied']:
                    color = self.theme['success']
                    status_text = "✅"
                elif status in ['Failed', 'Error']:
                    color = self.theme['danger']
                    status_text = "❌"
                elif status in ['Skipped', 'Not Applied']:
                    color = self.theme['text_muted']
                    status_text = "⏭️"
                else:
                    color = self.theme['warning']
                    status_text = "⏳"
                
                # Draw phase
                cv2.putText(panel, f"{status_text} {phase_name}:", (x_pos, y_pos),
                           self.font, 0.4, self.theme['text'], 1)
                cv2.putText(panel, status, (x_pos + 140, y_pos),
                           self.font, 0.4, color, 1)
                y_pos += line_height
            
            # Add timing if available
            if 'total_time' in phase_results:
                y_pos += 5
                cv2.line(panel, (x_pos, y_pos), (width - x_pos, y_pos), self.theme['border'], 1)
                y_pos += 15
                
                cv2.putText(panel, f"⏱ Total Time: {phase_results.get('total_time', 0):.2f}s", 
                           (x_pos, y_pos), self.font, 0.4, self.theme['text_secondary'], 1)
        else:
            cv2.putText(panel, "No phase data available", (x_pos, y_pos),
                       self.font, 0.4, self.theme['text_muted'], 1)
        
        # Add title bar
        panel = self._add_title_bar_to_panel(panel, "Processing Phases", None)
        
        return panel
    
    def _create_mask_levels_panel(self, mask_levels, height, width):
        """Create panel showing different mask threshold levels."""
        panel = self._create_panel_base(height - self.TITLE_HEIGHT, width)
        
        y_pos = 30
        x_pos = 15
        
        # Header
        self._draw_text_with_icon(panel, "🎯 Mask Levels", (x_pos, y_pos),
                                 self.font_large, 0.6, self.theme['accent'], 2)
        y_pos += 28
        
        if mask_levels and mask_levels.get('levels'):
            # Display mask thumbnails
            thumb_size = 50
            spacing = 8
            max_per_row = min(4, len(mask_levels['levels']))
            
            for i, (level, label) in enumerate(zip(
                mask_levels['levels'][:max_per_row], 
                mask_levels.get('labels', ['0.3', '0.4', '0.5', '0.6'])[:max_per_row]
            )):
                x = x_pos + i * (thumb_size + spacing)
                
                # Resize mask for thumbnail
                if len(level.shape) == 3:
                    level = level[:, :, 0]
                thumb = cv2.resize(level, (thumb_size, thumb_size))
                thumb_colored = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
                
                # Add to panel
                panel[y_pos:y_pos+thumb_size, x:x+thumb_size] = thumb_colored
                cv2.rectangle(panel, (x, y_pos), (x+thumb_size, y_pos+thumb_size), 
                             self.theme['border_light'], 1)
                
                # Label
                cv2.putText(panel, f"T={label}", (x, y_pos+thumb_size+12),
                           self.font, 0.3, self.theme['text_secondary'], 1)
            
            y_pos += thumb_size + 30
            
            # Show best threshold
            best = mask_levels.get('best_threshold', '0.5')
            cv2.putText(panel, f"Best Threshold: {best}", (x_pos, y_pos),
                       self.font, 0.4, self.theme['success'], 1)
            y_pos += 20
            
            # Show mask area info
            area = mask_levels.get('area_ratio', 0)
            cv2.putText(panel, f"Mask Area: {area:.1f}% of image", (x_pos, y_pos),
                       self.font, 0.4, self.theme['text_secondary'], 1)
        else:
            cv2.putText(panel, "No mask levels available", (x_pos, y_pos),
                       self.font, 0.4, self.theme['text_muted'], 1)
        
        # Add title bar
        panel = self._add_title_bar_to_panel(panel, "Mask Levels", None)
        
        return panel
    
    def _create_color_panel(self, color_results, health_assessment, height, width):
        """Create color analysis panel."""
        panel = self._create_panel_base(height - self.TITLE_HEIGHT, width)
        
        y_pos = 30
        x_pos = 15
        line_height = 18
        
        # Header
        self._draw_text_with_icon(panel, "🎨 Color Analysis", (x_pos, y_pos),
                                 self.font_large, 0.6, self.theme['accent'], 2)
        y_pos += 28
        
        if color_results:
            # Mode badge
            mode = color_results.get('analysis_mode', 'unknown').upper()
            badge_color = self.theme['accent'] if mode == 'HYBRID' else self.theme['text_secondary']
            cv2.rectangle(panel, (x_pos, y_pos-12), (x_pos + 70, y_pos+5), 
                         self.theme['border'], -1)
            cv2.putText(panel, mode, (x_pos + 6, y_pos), 
                       self.font, 0.4, badge_color, 1)
            y_pos += line_height + 5
            
            # Statistics with color swatch
            if 'statistics' in color_results:
                stats = color_results['statistics']
                mean = stats.get('mean', [0, 0, 0])
                std = stats.get('std', [0, 0, 0])
                
                # Color swatch
                swatch_size = 18
                mean_color = tuple(int(c) for c in mean)
                cv2.rectangle(panel, (x_pos, y_pos-12), 
                             (x_pos+swatch_size, y_pos+swatch_size-12), 
                             mean_color, -1)
                cv2.rectangle(panel, (x_pos, y_pos-12), 
                             (x_pos+swatch_size, y_pos+swatch_size-12), 
                             self.theme['border_light'], 1)
                
                # Mean RGB
                cv2.putText(panel, f"Mean: [{mean[0]:.0f}, {mean[1]:.0f}, {mean[2]:.0f}]", 
                           (x_pos + swatch_size + 6, y_pos), 
                           self.font, 0.35, self.theme['text'], 1)
                y_pos += line_height
                
                # Std Dev
                cv2.putText(panel, f"Std:  [{std[0]:.0f}, {std[1]:.0f}, {std[2]:.0f}]", 
                           (x_pos + swatch_size + 6, y_pos), 
                           self.font, 0.35, self.theme['text_secondary'], 1)
                y_pos += line_height + 3
            
            # Dominant colors
            if 'dominant_colors' in color_results and color_results['dominant_colors']:
                self._draw_text_with_icon(panel, "Dominant:", (x_pos, y_pos),
                                         self.font, 0.4, self.theme['text_secondary'], 1)
                y_pos += 16
                
                swatch_w = 30
                swatch_h = 18
                max_swatches = min(4, len(color_results['dominant_colors']))
                x_start = x_pos
                
                for i in range(max_swatches):
                    color = color_results['dominant_colors'][i]
                    rgb = tuple(int(c) for c in color['rgb'][:3])
                    pct = color['percentage']
                    
                    x = x_start + i * (swatch_w + 5)
                    
                    # Draw swatch
                    cv2.rectangle(panel, (x, y_pos), (x + swatch_w, y_pos + swatch_h), rgb, -1)
                    cv2.rectangle(panel, (x, y_pos), (x + swatch_w, y_pos + swatch_h), 
                                 self.theme['border_light'], 1)
                    
                    # Percentage
                    cv2.putText(panel, f"{pct:.0f}%", (x + 2, y_pos + swatch_h + 10),
                               self.font, 0.3, self.theme['text_secondary'], 1)
                
                y_pos += swatch_h + 18
            
            # Ratios
            if 'ratios' in color_results:
                ratios = color_results['ratios']
                ratio_text = f"G/R: {ratios.get('green_red_ratio', 0):.2f}  "
                ratio_text += f"Chl: {ratios.get('chlorophyll_index', 0):.2f}"
                
                cv2.putText(panel, ratio_text, (x_pos, y_pos),
                           self.font, 0.35, self.theme['text_secondary'], 1)
                y_pos += line_height
            
            # Health section
            if health_assessment and 'category' in health_assessment:
                y_pos += 3
                cv2.line(panel, (x_pos, y_pos), (width - x_pos, y_pos), 
                        self.theme['border'], 1)
                y_pos += 10
                
                health_score = health_assessment.get('health_score', 0)
                category = health_assessment.get('category', 'Unknown')
                
                # Color based on health
                if health_score > 75:
                    color = self.theme['success']
                elif health_score > 50:
                    color = self.theme['warning']
                else:
                    color = self.theme['danger']
                
                # Health bar
                bar_width = 100
                bar_x = x_pos
                bar_y = y_pos
                bar_height = 8
                
                # Background
                cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                             self.theme['border'], -1)
                # Fill
                fill_width = int((health_score / 100) * bar_width)
                cv2.rectangle(panel, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), 
                             color, -1)
                
                # Label
                cv2.putText(panel, f"{category} ({health_score:.0f}/100)", 
                           (bar_x + bar_width + 6, bar_y + bar_height - 1),
                           self.font, 0.35, color, 1)
                y_pos += bar_height + 12
                
                # Quick indicators (2 most important)
                if 'indicators' in health_assessment:
                    indicators = health_assessment['indicators']
                    shown = 0
                    for key, value in indicators.items():
                        if shown >= 2:
                            break
                        key_pretty = key.replace('_', ' ').title()
                        cv2.putText(panel, f"• {key_pretty}: {value}", 
                                   (x_pos + 5, y_pos), 
                                   self.font, 0.3, self.theme['text_muted'], 1)
                        y_pos += 14
                        shown += 1
        else:
            cv2.putText(panel, "No color data available", (x_pos, y_pos),
                       self.font, 0.4, self.theme['text_muted'], 1)
        
        # Add title bar
        panel = self._add_title_bar_to_panel(panel, "Color Analysis", None)
        
        return panel
    
    def _create_info_bar(self, original, quality_score, color_results,
                        health_assessment, processing_time, metadata):
        """Create information bar at bottom."""
        info_height = 50
        w = 800  # Will be resized
        
        panel = np.zeros((info_height, w, 3), dtype=np.uint8)
        panel[:] = self.theme['bg']
        
        # Top border line
        cv2.line(panel, (0, 0), (w, 0), self.theme['border'], 2)
        
        x_pos = 15
        y_pos = 30
        spacing = 110
        
        # Image info
        img_h, img_w = original.shape[:2]
        self._draw_text_with_icon(panel, f"📷 {img_w}×{img_h}", 
                                 (x_pos, y_pos),
                                 self.font, 0.4, self.theme['text_secondary'], 1)
        x_pos += spacing
        
        # Processing time
        if processing_time:
            self._draw_text_with_icon(panel, f"⏱ {processing_time:.1f}s", 
                                     (x_pos, y_pos),
                                     self.font, 0.4, self.theme['text_secondary'], 1)
        x_pos += spacing
        
        # Quality score
        if quality_score is not None:
            score_pct = quality_score * 100
            grade = self._get_grade(score_pct)
            
            if score_pct >= 70:
                color = self.theme['success']
            elif score_pct >= 40:
                color = self.theme['warning']
            else:
                color = self.theme['danger']
            
            self._draw_text_with_icon(panel, f"⭐ {grade} ({score_pct:.0f}%)", 
                                     (x_pos, y_pos),
                                     self.font, 0.4, color, 1)
        x_pos += spacing
        
        # Health score
        if health_assessment and 'health_score' in health_assessment:
            health = health_assessment['health_score']
            if health > 75:
                color = self.theme['success']
            elif health > 50:
                color = self.theme['warning']
            else:
                color = self.theme['danger']
            
            self._draw_text_with_icon(panel, f"💚 {health:.0f}/100", 
                                     (x_pos, y_pos),
                                     self.font, 0.4, color, 1)
        x_pos += spacing
        
        # Color mode
        if color_results and 'analysis_mode' in color_results:
            self._draw_text_with_icon(panel, f"🔬 {color_results['analysis_mode'].upper()}", 
                                     (x_pos, y_pos),
                                     self.font, 0.4, self.theme['text_secondary'], 1)
        
        # Pixel info
        if color_results:
            pixels = color_results.get('total_pixels', 0)
            x_pos = w - 100
            cv2.putText(panel, f"Px: {pixels:,}", (x_pos, y_pos),
                       self.font, 0.35, self.theme['text_muted'], 1)
        
        return panel
    
    def _create_legend(self):
        """Create color legend."""
        legend_height = 25
        w = 800
        
        panel = np.zeros((legend_height, w, 3), dtype=np.uint8)
        panel[:] = self.theme['bg']
        
        y_pos = 16
        x_pos = 15
        
        legend_items = [
            ("🟢 Excellent", self.theme['success']),
            ("🟡 Good", self.theme['warning']),
            ("🔴 Needs Attention", self.theme['danger'])
        ]
        
        spacing = 140
        for item, color in legend_items:
            cv2.putText(panel, item, (x_pos, y_pos),
                       self.font, 0.35, color, 1)
            x_pos += spacing
        
        return panel
    
    def _assemble_dashboard(self, main_panels, info_bar, legend=None):
        """Assemble all components into final dashboard."""
        spacing = 3
        
        # Start with main panels
        current = main_panels
        
        # Add info bar
        if info_bar is not None:
            info_width = current.shape[1]
            info_resized = cv2.resize(info_bar, (info_width, info_bar.shape[0]))
            current = np.vstack([current, 
                                np.zeros((spacing, info_width, 3), dtype=np.uint8),
                                info_resized])
        
        # Add legend
        if legend is not None:
            legend_width = current.shape[1]
            legend_resized = cv2.resize(legend, (legend_width, legend.shape[0]))
            current = np.vstack([current,
                                np.zeros((spacing, legend_width, 3), dtype=np.uint8),
                                legend_resized])
        
        # Add controls hint
        if self.show_controls:
            controls_height = 20
            controls = np.zeros((controls_height, current.shape[1], 3), dtype=np.uint8)
            controls[:] = self.theme['bg']
            
            cv2.putText(controls, "ESC: Close  |  S: Save  |  R: Refresh  |  1:Dark  2:Light  3:Nature", 
                       (10, 14), self.font, 0.3, self.theme['text_muted'], 1)
            
            current = np.vstack([current,
                                np.zeros((spacing, current.shape[1], 3), dtype=np.uint8),
                                controls])
        
        return current
    
    def _draw_text_with_icon(self, panel, text, pos, font, scale, color, thickness=1):
        """Draw text with icon (emoji) support."""
        cv2.putText(panel, text, pos, font, scale, color, thickness)
    
    def _get_grade(self, score):
        """Convert score to letter grade."""
        if score >= 85:
            return "A"
        elif score >= 70:
            return "B"
        elif score >= 55:
            return "C"
        elif score >= 40:
            return "D"
        else:
            return "F"
    
    def show_dashboard(self, dashboard, window_name=None):
        """Display dashboard in a window with interactive controls."""
        if window_name is None:
            window_name = self.window_name
        
        # Resize if too large
        max_h = 1000
        max_w = 2000
        h, w = dashboard.shape[:2]
        
        if h > max_h or w > max_w:
            scale = min(max_h / h, max_w / w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            dashboard = cv2.resize(dashboard, (new_w, new_h))
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, dashboard)
        cv2.resizeWindow(window_name, dashboard.shape[1], dashboard.shape[0])
        
        # Print instructions
        self._print_instructions()
        
        # Handle key presses
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('s') or key == ord('S'):
                self._save_screenshot(dashboard)
            elif key == ord('r') or key == ord('R'):
                cv2.imshow(window_name, dashboard)
            elif key == ord('1'):
                self.theme = self.THEMES['dark']
                logger.info("Switched to Dark theme")
            elif key == ord('2'):
                self.theme = self.THEMES['light']
                logger.info("Switched to Light theme")
            elif key == ord('3'):
                self.theme = self.THEMES['nature']
                logger.info("Switched to Nature theme")
        
        cv2.destroyWindow(window_name)
    
    def _print_instructions(self):
        """Print keyboard shortcuts."""
        print("\n" + "="*60)
        print("🌿 LEAF ANALYSIS DASHBOARD")
        print("="*60)
        print("Keyboard Shortcuts:")
        print("  ESC  - Close dashboard")
        print("  S    - Save screenshot")
        print("  R    - Refresh view")
        print("  1    - Dark theme")
        print("  2    - Light theme")
        print("  3    - Nature theme")
        print("="*60 + "\n")
    
    def _save_screenshot(self, image):
        """Save screenshot with timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"leaf_analysis_{timestamp}.png"
        cv2.imwrite(filename, image)
        logger.info(f"💾 Screenshot saved: {filename}")
        print(f"\n💾 Screenshot saved: {filename}\n")
    
    def clear_cache(self):
        """Clear any cached data."""
        pass


# Convenience function for backward compatibility
def show_before_after(original, isolated, mask, quality_score=None, 
                     color_results=None, health_assessment=None,
                     processing_time=None, theme='dark',
                     phase_results=None, mask_levels=None):
    """
    Display enhanced before/after comparison with all phases and mask levels.
    """
    try:
        ui = LeafUI(theme=theme)
        
        dashboard = ui.create_dashboard(
            original, isolated, mask,
            quality_score, color_results, health_assessment,
            processing_time,
            phase_results, mask_levels
        )
        
        ui.show_dashboard(dashboard)
        
    except Exception as e:
        logger.error(f"Error displaying comparison: {e}")
        import traceback
        traceback.print_exc()
        # Fallback: show isolated leaf
        cv2.imshow("Isolated Leaf", isolated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()