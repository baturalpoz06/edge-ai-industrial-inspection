"""Readable diagnostic panel; no ground-truth inputs enter rendering or decisions."""
import os
import re
import subprocess
import sys
import cv2
import numpy as np
from inspection.localization import views


def gui_available():
    match = re.search(r'^\s*GUI:\s*(.*)$', cv2.getBuildInformation(), re.MULTILINE)
    backend = match.group(1).strip() if match else ''
    if not backend or backend.upper() == 'NONE':
        return False, 'Installed OpenCV has GUI: NONE; headless panels enabled'
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return False, 'No display environment; headless panels enabled'
    return True, 'OpenCV GUI backend '+backend+'; runtime window creation still required'


def probe_gui(timeout=5):
    ready, reason = gui_available()
    if not ready:
        return False, reason
    code = "import cv2; cv2.namedWindow('inspection-probe'); cv2.waitKey(1); cv2.destroyAllWindows()"
    try:
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True,
                                text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, 'GUI probe unavailable; headless fallback: '+str(error)
    if result.returncode != 0:
        return False, 'GUI probe failed; headless fallback: '+result.stderr[-1000:]
    return True, reason+'; bounded subprocess window probe passed'


def panel(rgb, result, identity, rolling_fps, filename):
    rendered = views(rgb,result['anomaly_map'],identity['thresholds']['pixel'],result['mask'])
    scale = 2*identity['thresholds']['pixel']
    count = int(rendered['mask'].sum())
    canvas = np.zeros((460,1024,3),np.uint8)
    canvas[30:286] = np.concatenate([rendered[k] for k in ['original','heatmap','overlay','binary']],axis=1)
    text = [
        (12,20,'Original RGB'),(270,20,'Predicted heatmap'),(525,20,'Exact mask overlay'),(782,20,'Raw binary pixel mask'),
        (12,310,f"{identity['category']} | {result['decision']} | score {result['score']:.5f} | image cutoff {identity['thresholds']['image']:.5f}"),
        (12,335,f"Frame processing {result['timing'].get('frame_processing_ms',result['timing']['processing_ms']):.2f} ms | rolling processing FPS {rolling_fps:.2f}"),
        (12,360,f"Checkpoint {identity['checkpoint_sha256'][:24]} | {filename[-65:]}"),
        (12,385,f"Pixel cutoff {identity['thresholds']['pixel']:.5f} (50% of heat scale 0..{scale:.3f}); mask {count}/65536 pixels ({count/65536:.2%})"),
        (12,410,'Red/white region = exact thresholded anomaly mask; coarse localization, not ground-truth segmentation.'),
        (12,440,'Space/p pause | r resume | n next/pause | q/Esc exit | RESEARCH DEMO; no safety assurance'),
    ]
    color = (80,210,80) if result['decision']=='NORMAL' else (80,100,255)
    for x,y,s in text:
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.43,color if y==310 else (235,235,235),1,cv2.LINE_AA)
    return canvas
