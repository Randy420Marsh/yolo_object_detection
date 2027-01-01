#!/usr/bin/env python3
"""
Test script for the new image folder processing and scaling features
"""

import os
import sys
import shutil
import tempfile
import time
import tkinter as tk
import cv2
import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace

# Add the current directory to Python path to import from main
sys.path.append('.')

# Import the scaling utilities
import main as app
from main import (
    calculate_optimal_dimensions, 
    gpu_scale_image, 
    parse_scale_string,
    gpu_scale_image
)

def create_test_images():
    """Create test images for testing"""
    # Use a temporary folder, it is deleted after the test
    test_dir = Path(tempfile.mkdtemp(prefix="yolo_test_images_"))
    
    # Create different sized test images
    test_images = [
        (640, 480, "landscape"),
        (480, 640, "portrait"), 
        (512, 512, "square"),
        (1920, 1080, "hd"),
        (3840, 2160, "4k")
    ]
    
    print("Creating test images...")
    for width, height, name in test_images:
        # Create a test image with some content
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add some colored rectangles
        cv2.rectangle(img, (50, 50), (width-50, height-50), (0, 255, 0), 3)
        cv2.rectangle(img, (100, 100), (width-100, height-100), (255, 0, 0), 2)
        cv2.rectangle(img, (150, 150), (width-150, height-150), (0, 0, 255), 1)
        
        # Add text
        cv2.putText(img, f"{width}x{height}", (200, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        filename = test_dir / f"test_{name}_{width}x{height}.jpg"
        cv2.imwrite(str(filename), img)
        print(f"Created: {filename}")
    
    return test_dir

def test_scaling_utilities():
    """Test the scaling utility functions"""
    print("\nTesting scaling utilities...")
    
    # Test parse_scale_string
    test_scales = ["512x512", "512x768", "768x512", "1024x1024", "auto", "none", "custom"]
    for scale in test_scales:
        width, height = parse_scale_string(scale)
        print(f"Scale '{scale}' -> {width}x{height}")
    
    # Test calculate_optimal_dimensions
    test_cases = [
        (640, 480, 512, 512, True),   # Landscape to square, maintain aspect
        (480, 640, 512, 512, True),   # Portrait to square, maintain aspect
        (1920, 1080, 1024, 1024, True), # HD to square, maintain aspect
        (640, 480, 512, 512, False),  # Don't maintain aspect
    ]
    
    for orig_w, orig_h, target_w, target_h, maintain_aspect in test_cases:
        opt_w, opt_h = calculate_optimal_dimensions(orig_w, orig_h, target_w, target_h, maintain_aspect)
        print(f"Original {orig_w}x{orig_h} -> Optimal {opt_w}x{opt_h} (maintain aspect: {maintain_aspect})")
        
        # Verify multiples of 8
        assert opt_w % 8 == 0, f"Width {opt_w} is not multiple of 8"
        assert opt_h % 8 == 0, f"Height {opt_h} is not multiple of 8"

def test_gpu_scaling():
    """Test GPU scaling functionality"""
    print("\nTesting GPU scaling...")
    
    # Create a test image
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Test different target dimensions
    test_targets = [(512, 512), (512, 768), (768, 512), (1024, 1024)]
    
    for target_w, target_h in test_targets:
        try:
            # Test GPU scaling (will fallback to CPU if GPU not available)
            scaled_img = gpu_scale_image(test_img, target_w, target_h, 
                                       torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            
            print(f"Scaling {test_img.shape[1]}x{test_img.shape[0]} -> {scaled_img.shape[1]}x{scaled_img.shape[0]}")
            
            # Verify dimensions
            assert scaled_img.shape[1] == target_w, f"Width mismatch: {scaled_img.shape[1]} != {target_w}"
            assert scaled_img.shape[0] == target_h, f"Height mismatch: {scaled_img.shape[0]} != {target_h}"
            
        except Exception as e:
            print(f"Scaling to {target_w}x{target_h} failed: {e}")
            raise

def test_image_folder_processing():
    """Test image folder processing functionality"""
    print("\nTesting image folder processing...")
    
    # Create test images
    test_dir = create_test_images()
    
    # Test recursive vs non-recursive search
    from main import DetectionGUI
    
    # Create a minimal GUI instance for testing
    try:
        # This will test the image detection functionality
        gui = DetectionGUI()
        
        # Test image detection
        gui.image_folder_var.set(str(test_dir))
        gui.recursive_subfolders_var.set(False)
        gui._detect_image_files(str(test_dir))
        gui.root.destroy()
        
        print("Image folder processing test completed successfully!")
        
    except tk.TclError as e:
        print(f"Image folder processing test skipped, no display: {e}")
    except Exception as e:
        print(f"Image folder processing test failed: {e}")
        raise
    
    finally:
        # Cleanup test images
        if test_dir.exists():
            shutil.rmtree(test_dir)
            print("Cleaned up test images")

class FakeModel:
    """Stands in for YOLO: finds one person and one car in every image"""
    names = {0: "person", 1: "car"}
    overrides = {"imgsz": 1024}  # Trained at this size
    
    def __init__(self, model_path):
        pass
    
    def to(self, device):
        return self
    
    def add_callback(self, event, callback):
        self.callback = callback
    
    def track(self, frame, **kwargs):
        """Like YOLO.track: runs the callback before tracking and returns boxes with IDs"""
        predictor = SimpleNamespace(dataset=SimpleNamespace())
        self.callback(predictor)
        self.calls = getattr(self, "calls", []) + [(predictor.dataset.fps, kwargs)]
        result = self(frame)[0]
        result.boxes.id = torch.tensor([1.0, 2.0])
        return [result]
    
    def __call__(self, frame, **kwargs):
        # The objects move from image to image, as they do in unrelated images
        h, w = frame.shape[:2]
        x = int(frame[0, 0, 0]) % 5 * w // 10
        boxes = torch.tensor([[x, 0, x + w // 10, h // 4], [x, h // 2, x + w // 10, h]], dtype=torch.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=boxes, conf=torch.tensor([0.9, 0.8]), cls=torch.tensor([0.0, 1.0])))]

def test_image_folder_detection():
    """Test that every image in a folder is detected and that only selected objects are saved"""
    print("\nTesting image folder detection...")
    
    test_dir = Path(tempfile.mkdtemp(prefix="yolo_test_detection_"))
    original_model, app.YOLO = app.YOLO, FakeModel
    try:
        image_dir = test_dir / "images"
        image_dir.mkdir()
        for i in range(20):
            cv2.imwrite(str(image_dir / f"{i:02d}.png"), np.full((200, 200, 3), i, dtype=np.uint8))
        
        # Without selection both objects count, with a selection only the selected one
        for selected, expected in ((None, 40), (["car"], 20)):
            output_dir = test_dir / f"output_{expected}"
            player = app.VideoPlayer(str(image_dir), "image_folder", "fake.pt", output_dir=str(output_dir),
                                     detection_fps=5.0, track_specific_objects=selected is not None,
                                     track_object_classes=selected)
            while True:
                frame, ret = player._get_next_image_frame()
                if frame is None:
                    break
                player._process_frame(frame)
                player.current_frame += 1
            
            crops = [f.name for f in (output_dir / "cropped").iterdir()]
            frames = list((output_dir / "full").iterdir())
            print(f"Selected {selected or 'all'}: {len(frames)} images, {len(crops)} objects saved")
            assert len(frames) == 20, f"{len(frames)} of 20 images were detected"
            assert len(crops) == expected, f"{len(crops)} objects saved instead of {expected}"
            assert not selected or all(name.startswith("car_") for name in crops), "Unselected object saved"
    finally:
        app.YOLO = original_model
        shutil.rmtree(test_dir)

def test_video_tracking():
    """Test detection in video time and the choice of tracker"""
    print("\nTesting video tracking...")
    
    test_dir = Path(tempfile.mkdtemp(prefix="yolo_test_tracking_"))
    original_model, app.YOLO = app.YOLO, FakeModel
    original_available = app.tracker_available
    try:
        video = str(test_dir / "video.mp4")
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (200, 200))
        for i in range(60):
            writer.write(np.full((200, 200, 3), 100, dtype=np.uint8))
        writer.release()
        
        def play(**settings):
            player = app.VideoPlayer(video, "video_file", "fake.pt", output_dir=str(test_dir / "output"),
                                     detection_fps=5.0, save_cropped=False, save_frames=False, **settings)
            while True:
                ret, frame = player.cap.read()
                if not ret:
                    break
                player._process_frame(frame)
                player.current_frame += 1
            player.cap.release()
            return player
        
        # 2 seconds of video at 5 detections per second, however fast the computer is
        player = play()
        calls = player.model.calls
        assert len(calls) == 10, f"{len(calls)} detections instead of 10"
        assert all(abs(fps - 5.0) < 0.01 for fps, _ in calls), "The tracker got the wrong time between detections"
        assert all(args["imgsz"] == 1024 and args["tracker"] == "ultralytics-tracker.yaml" for _, args in calls)
        
        # A selected size wins over the trained one
        assert all(args["imgsz"] == 960 for _, args in play(detection_size="960").model.calls)
        assert app.get_detection_size(SimpleNamespace(overrides={})) == 640, "No default size"
        
        # SORT when selected, and when the installed Ultralytics does not have the newer tracker
        assert play(tracker_name="SORT").tracker is not None
        app.tracker_available = lambda name: name == "SORT"
        player = play()
        assert player.tracker_name == "SORT" and player.detection_count > 0, "No fallback to SORT"
        print("10 detections in 2 seconds of video, both trackers work")
    finally:
        app.YOLO, app.tracker_available = original_model, original_available
        shutil.rmtree(test_dir)

def test_stop_does_not_block():
    """Test that stopping returns at once and that detection can start again afterwards"""
    print("\nTesting stop and restart...")
    
    try:
        gui = app.DetectionGUI()
    except tk.TclError as e:
        print(f"Stop test skipped, no display: {e}")
        return
    
    runs = []
    
    def slow_run(settings):
        runs.append(settings)
        time.sleep(1.0)
        gui._call_in_gui(gui._on_detection_finished)
    
    def wait_until_finished():
        deadline = time.time() + 10
        while gui.detection_running and time.time() < deadline:
            gui.root.update()
            time.sleep(0.01)
        assert not gui.detection_running, "Detection did not finish"
    
    test_dir = Path(tempfile.mkdtemp(prefix="yolo_test_stop_"))
    try:
        (test_dir / "fake.pt").touch()
        (test_dir / "fake.mp4").touch()
        gui.model_path_var.set(str(test_dir / "fake.pt"))
        gui.video_path_var.set(str(test_dir / "fake.mp4"))
        gui.output_dir_var.set(str(test_dir / "output"))
        gui.selected_classes = {"person"}
        gui._run_detection_with_classes = slow_run
        
        for _ in range(2):
            gui._start_detection()
            start = time.time()
            gui._stop_detection()
            assert time.time() - start < 0.5, "Stop blocked the GUI"
            wait_until_finished()
        assert len(runs) == 2, f"{len(runs)} runs instead of 2"
        print("Stop returned at once and detection started again")
    finally:
        gui._on_close()
        gui.root.mainloop()
        shutil.rmtree(test_dir)

def main():
    """Main test function"""
    print("Testing new image processing and scaling features...")
    print("=" * 60)
    
    try:
        # Test scaling utilities
        test_scaling_utilities()
        
        # Test GPU scaling
        test_gpu_scaling()
        
        # Test image folder processing
        test_image_folder_processing()
        
        # Test detection in image folders
        test_image_folder_detection()
        
        # Test tracking in videos
        test_video_tracking()
        
        # Test stopping and restarting
        test_stop_does_not_block()
        
        print("\n" + "=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
