from angle_calculator import AngleCalculator
from mediapipe.python.solutions.pose import PoseLandmark

class ExerciseTracker:
    """
    State Machine for Exercise Repetition Counting.
    
    Tracks exercise progress through "up" and "down" states based on joint angles.
    Prevents false counts with timing requirements and angle thresholds.
    """
    
    def __init__(self, exercise_type):
        """
        Initialize tracker for specific exercise type.
        
        Args:
            exercise_type: 'bicep_curl', 'pushup', or 'deadlift'
        """
        self.exercise_type = exercise_type
        self.state = "down"  # Current state: "down" or "up"
        self.rep_count = 0
        self.angle_calculator = AngleCalculator()
        self.frames_since_last_rep = 0  # Prevents rapid counting
        self.frames_in_current_state = 0  # Requires holding position
        
        # Exercise-specific timing requirements (at 25 FPS video)
        if exercise_type == 'deadlift':
            self.min_frames_between_reps = 60  # 2.4 seconds between reps
            self.min_state_duration = 20  # Must hold position for 0.8 seconds
        else:
            self.min_frames_between_reps = 15  # 0.6 seconds between reps
            self.min_state_duration = 8  # Must hold position for 0.32 seconds
        
        # Load exercise-specific angle thresholds and landmarks
        self.config = self._get_exercise_config(exercise_type)
    
    def _get_exercise_config(self, exercise_type):
        """
        Define angle thresholds and body landmarks for each exercise.
        
        Returns:
            config: Dictionary with landmarks, thresholds, and tracking method
        """
        configs = {
            'bicep_curl': {
                'name': 'Bicep Curl',
                'landmarks': {
                    # Track elbow angle: shoulder -> elbow -> wrist
                    'left': [PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST],
                    'right': [PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST]
                },
                'down_threshold': 160,  # Arm extended (starting position)
                'up_threshold': 50,     # Arm contracted (curled up)
                'use_min_angle': True   # Use most restrictive arm (prevents half reps)
            },
            'pushup': {
                'name': 'Pushup',
                'landmarks': {
                    # Track elbow angle: shoulder -> elbow -> wrist
                    'left': [PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST],
                    'right': [PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST]
                },
                'down_threshold': 90,   # Elbows bent (chest near ground)
                'up_threshold': 160,    # Arms extended (plank position)
                'use_min_angle': True
            },
            'deadlift': {
                'name': 'Deadlift',
                'landmarks': {
                    # Track hip angle: shoulder -> hip -> knee
                    'left': [PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE],
                    'right': [PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE]
                },
                'down_threshold': 155,  # Bent forward (picking up weight)
                'up_threshold': 160,    # Standing upright (lockout position)
                'use_min_angle': False  # Use average of both sides
            }
        }
        return configs.get(exercise_type, configs['bicep_curl'])
    
    def update(self, landmarks, frame_width, frame_height, pose_estimator):
        """
        Process current frame and update rep count if state changes.
        
        Args:
            landmarks: 33 body landmarks from BlazePose
            frame_width: Video frame width
            frame_height: Video frame height
            pose_estimator: PoseEstimator instance
            
        Returns:
            angle: Current joint angle in degrees (or None if not detected)
            state: Current state ("up" or "down")
            rep_count: Total completed repetitions
        """
        if not landmarks:
            return None, self.state, self.rep_count
        
        # Calculate joint angles for both left and right sides
        left_angle = self._calculate_side_angle(
            landmarks, self.config['landmarks']['left'],
            frame_width, frame_height, pose_estimator
        )
        
        right_angle = self._calculate_side_angle(
            landmarks, self.config['landmarks']['right'],
            frame_width, frame_height, pose_estimator
        )
        
        # Combine left and right angles based on exercise requirements
        if self.config['use_min_angle']:
            # Use minimum angle (ensures both sides complete full range of motion)
            angles = [a for a in [left_angle, right_angle] if a is not None]
            angle = min(angles) if angles else None
        else:
            # Use average angle (for symmetric movements like deadlift)
            angles = [a for a in [left_angle, right_angle] if a is not None]
            angle = sum(angles) / len(angles) if angles else None
        
        # Run state machine to check for rep transitions
        if angle is not None:
            self._update_state(angle)
        
        # Increment frame counter (used for timing requirements)
        self.frames_since_last_rep += 1
        
        return angle, self.state, self.rep_count
    
    def _calculate_side_angle(self, landmarks, landmark_ids, frame_width, frame_height, pose_estimator):
        """
        Calculate angle for one side of the body (left or right).
        
        Args:
            landmarks: All body landmarks
            landmark_ids: Three landmark IDs forming the angle
            frame_width: Frame width for coordinate conversion
            frame_height: Frame height for coordinate conversion
            pose_estimator: PoseEstimator instance
            
        Returns:
            angle: Calculated angle in degrees, or None if landmarks not visible
        """
        # Get pixel coordinates for the three landmark points
        points = []
        for landmark_id in landmark_ids:
            coord = pose_estimator.get_landmark_coords(landmarks, landmark_id, frame_width, frame_height)
            if coord is None:
                return None  # Landmark not visible
            points.append(coord)
        
        # Calculate angle using the three points
        return self.angle_calculator.calculate_angle(points[0], points[1], points[2])
    
    def _update_state(self, angle):
        """
        State machine logic - checks if angle crosses thresholds to change state.
        
        Prevents false counts by requiring:
        1. Minimum time holding current position (min_state_duration)
        2. Minimum time since last rep (min_frames_between_reps)
        
        Args:
            angle: Current joint angle in degrees
        """
        # Track how long we've been in current state
        self.frames_in_current_state += 1
        
        if self.exercise_type == 'pushup':
            # Pushup: Arms extended (up) -> bent (down) -> extended (up) = 1 rep
            if self.state == "up" and angle < self.config['down_threshold']:
                # Going down - elbows bending
                if self.frames_in_current_state >= self.min_state_duration:
                    self.state = "down"
                    self.frames_in_current_state = 0
            elif self.state == "down" and angle > self.config['up_threshold']:
                # Going up - completing the rep
                if self.frames_since_last_rep >= self.min_frames_between_reps and self.frames_in_current_state >= self.min_state_duration:
                    self.state = "up"
                    self.rep_count += 1
                    self.frames_since_last_rep = 0
                    self.frames_in_current_state = 0
                    
        elif self.exercise_type == 'deadlift':
            # Deadlift: Standing (up) -> bent forward (down) -> standing (up) = 1 rep
            if self.state == "up" and angle < self.config['down_threshold']:
                # Bending down to pick up weight
                if self.frames_in_current_state >= self.min_state_duration:
                    self.state = "down"
                    self.frames_in_current_state = 0
            elif self.state == "down" and angle > self.config['up_threshold']:
                # Standing up - completing the rep
                if self.frames_since_last_rep >= self.min_frames_between_reps and self.frames_in_current_state >= self.min_state_duration:
                    self.state = "up"
                    self.rep_count += 1
                    self.frames_since_last_rep = 0
                    self.frames_in_current_state = 0
                    
        else:
            # Bicep curl: Arm extended (down) -> contracted (up) -> extended (down) = 1 rep
            if self.state == "down" and angle < self.config['up_threshold']:
                # Curling up - arm contracting
                if self.frames_in_current_state >= self.min_state_duration:
                    self.state = "up"
                    self.frames_in_current_state = 0
            elif self.state == "up" and angle > self.config['down_threshold']:
                # Lowering down - completing the rep
                if self.frames_since_last_rep >= self.min_frames_between_reps and self.frames_in_current_state >= self.min_state_duration:
                    self.state = "down"
                    self.rep_count += 1
                    self.frames_since_last_rep = 0
                    self.frames_in_current_state = 0
    
    def reset(self):
        """Reset rep counter and state."""
        self.rep_count = 0
        self.state = "down"
        self.frames_since_last_rep = 0
        self.frames_in_current_state = 0
    
    def get_exercise_name(self):
        """Get the display name of the current exercise."""
        return self.config['name']
