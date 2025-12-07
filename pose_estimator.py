import cv2
import mediapipe as mp
import numpy as np

class PoseEstimator:
    """
    Pose Estimator using Google's BlazePose CNN Model.
    
    BlazePose extracts 33 body landmarks in real-time for exercise tracking.
    Model complexity: 0=Lite (fastest), 1=Full (balanced), 2=Heavy (most accurate)
    """
    
    def __init__(self, model_complexity=1):
        """Initialize BlazePose with Full model (balanced speed/accuracy)."""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def detect_pose(self, frame):
        """
        Detect 33 body landmarks from video frame.
        
        Args:
            frame: Video frame in BGR format
            
        Returns:
            results: BlazePose detection results with landmarks
            frame_rgb: Frame converted to RGB
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.pose.process(frame_rgb)  # Run BlazePose inference
        frame_rgb.flags.writeable = True
        return results, frame_rgb
    
    def extract_landmarks(self, results):
        """
        Extract landmark coordinates (x, y, z, visibility) for all 33 points.
        
        Returns:
            landmarks: Dictionary with 33 landmark positions, or None if no person detected
        """
        if not results.pose_landmarks:
            return None
        
        landmarks = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            landmarks[idx] = {
                'x': landmark.x,         # Normalized x-coordinate [0-1]
                'y': landmark.y,         # Normalized y-coordinate [0-1]
                'z': landmark.z,         # Depth relative to hips
                'visibility': landmark.visibility  # Confidence score [0-1]
            }
        return landmarks
    
    def draw_landmarks(self, frame, results):
        """
        Draw skeleton overlay on video frame showing detected pose.
        
        Args:
            frame: Video frame
            results: BlazePose detection results
            
        Returns:
            frame: Frame with skeleton lines and joint points drawn
        """
        if results.pose_landmarks:
            # Draw skeleton connections (lines) and joints (circles)
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),  # Joint points
                self.mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)   # Skeleton lines
            )
        return frame
    
    def get_landmark_coords(self, landmarks, landmark_id, frame_width, frame_height):
        """
        Convert normalized landmark coordinates to pixel coordinates.
        
        Args:
            landmarks: Dictionary of all landmarks
            landmark_id: Specific landmark ID (e.g., LEFT_SHOULDER)
            frame_width: Video frame width in pixels
            frame_height: Video frame height in pixels
            
        Returns:
            (x, y): Pixel coordinates, or None if landmark not visible
        """
        if landmarks and landmark_id in landmarks:
            landmark = landmarks[landmark_id]
            # Convert normalized coordinates [0-1] to pixel coordinates
            x = int(landmark['x'] * frame_width)
            y = int(landmark['y'] * frame_height)
            return (x, y)
        return None
    
    def release(self):
        """Clean up and release BlazePose resources."""
        self.pose.close()
