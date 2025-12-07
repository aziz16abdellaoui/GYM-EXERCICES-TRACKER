import numpy as np
import math

class AngleCalculator:
    """
    Calculates angles between body joints for exercise tracking.
    Uses vector mathematics to determine joint angles (e.g., elbow, hip).
    """
    
    @staticmethod
    def calculate_angle(point_a, point_b, point_c):
        """
        Calculate angle formed by three body landmarks.
        
        Example: For elbow angle - shoulder (A), elbow (B), wrist (C)
        The angle at point B is calculated.
        
        Args:
            point_a: First point (x, y) - e.g., shoulder
            point_b: Vertex point (x, y) - e.g., elbow (the joint being measured)
            point_c: Third point (x, y) - e.g., wrist
            
        Returns:
            angle: Angle in degrees (0-180°)
        """
        if point_a is None or point_b is None or point_c is None:
            return None
        
        # Convert points to numpy arrays
        a = np.array(point_a)
        b = np.array(point_b)
        c = np.array(point_c)
        
        # Create vectors from vertex to other points
        ba = a - b  # Vector from B to A
        bc = c - b  # Vector from B to C
        
        # Calculate angle using dot product formula
        # cos(angle) = (ba · bc) / (|ba| × |bc|)
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
        # Ensure value is in valid range [-1, 1] to avoid math errors
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        # Convert from radians to degrees
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    
    @staticmethod
    def calculate_vertical_angle(point_a, point_b):
        """
        Calculate angle from vertical axis (unused in current implementation).
        
        Args:
            point_a: Upper point (x, y)
            point_b: Lower point (x, y)
            
        Returns:
            angle: Angle from vertical in degrees
        """
        if point_a is None or point_b is None:
            return None
        
        dx = point_b[0] - point_a[0]
        dy = point_b[1] - point_a[1]
        
        # Calculate angle from vertical
        angle = math.degrees(math.atan2(abs(dx), abs(dy)))
        return angle
