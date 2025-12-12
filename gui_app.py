import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import cv2
from PIL import Image, ImageTk
import threading
from pose_estimator import PoseEstimator
from exercise_tracker import ExerciseTracker

class FitnessTrackerGUI:
    """
    Main GUI Application for AI Fitness Tracker.
    
    Features:
    - Video file selection
    - Webcam support
    - Manual exercise selection (bicep, pushup, deadlift)
    - Real-time pose visualization with skeleton overlay
    - Live rep counting and state tracking
    - 60 FPS display with high-quality rendering
    """
    
    def __init__(self, root):
        """Initialize the GUI application."""
        self.root = root
        self.root.title("AI Fitness Tracker - BlazePose")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1e1e1e')  # Dark theme
        
        # Application state
        self.video_path = None
        self.is_processing = False
        self.is_webcam = False  # Flag to track if using webcam
        self.cap = None  # Video capture object
        self.pose_estimator = None  # BlazePose model
        self.exercise_tracker = None  # Rep counter
        self.detected_exercise = None
        self.detection_complete = False
        
        self.setup_ui()
    
    def setup_ui(self):
        """Create all GUI components (buttons, labels, video display)."""
        
        # ===== HEADER SECTION =====
        header_frame = tk.Frame(self.root, bg='#2d2d2d', height=80)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="🏋️ AI Fitness Tracker",
            font=("Arial", 24, "bold"),
            bg='#2d2d2d',
            fg='#00ff00'
        )
        title_label.pack(side=tk.LEFT, padx=20, pady=20)
        
        subtitle_label = tk.Label(
            header_frame,
            text="Powered by Google's BlazePose CNN",
            font=("Arial", 10),
            bg='#2d2d2d',
            fg='#888888'
        )
        subtitle_label.pack(side=tk.LEFT, padx=20, pady=20)
        
        # Control Panel
        control_frame = tk.Frame(self.root, bg='#2d2d2d')
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.select_btn = tk.Button(
            control_frame,
            text="📁 Select Video File",
            command=self.select_video,
            font=("Arial", 12, "bold"),
            bg='#4CAF50',
            fg='white',
            padx=20,
            pady=10,
            relief=tk.FLAT,
            cursor='hand2'
        )
        self.select_btn.pack(side=tk.LEFT, padx=10)
        
        self.webcam_btn = tk.Button(
            control_frame,
            text="📷 Use Webcam",
            command=self.use_webcam,
            font=("Arial", 12, "bold"),
            bg='#9C27B0',
            fg='white',
            padx=20,
            pady=10,
            relief=tk.FLAT,
            cursor='hand2'
        )
        self.webcam_btn.pack(side=tk.LEFT, padx=10)
        
        self.start_btn = tk.Button(
            control_frame,
            text="▶ Start Processing",
            command=self.start_processing,
            font=("Arial", 12, "bold"),
            bg='#2196F3',
            fg='white',
            padx=20,
            pady=10,
            relief=tk.FLAT,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.stop_btn = tk.Button(
            control_frame,
            text="⏹ Stop",
            command=self.stop_processing,
            font=("Arial", 12, "bold"),
            bg='#f44336',
            fg='white',
            padx=20,
            pady=10,
            relief=tk.FLAT,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=10)
        
        # Exercise selection dropdown
        tk.Label(
            control_frame,
            text="Exercise:",
            font=("Arial", 11, "bold"),
            bg='#2d2d2d',
            fg='#ffffff'
        ).pack(side=tk.LEFT, padx=(30, 5))
        
        self.exercise_var = tk.StringVar(value="biceps")
        self.exercise_dropdown = ttk.Combobox(
            control_frame,
            textvariable=self.exercise_var,
            values=["biceps", "pushup", "deadlift"],
            state="readonly",
            font=("Arial", 11),
            width=15
        )
        self.exercise_dropdown.pack(side=tk.LEFT, padx=5)
        
        # File info label
        self.file_label = tk.Label(
            control_frame,
            text="No video selected",
            font=("Arial", 10),
            bg='#2d2d2d',
            fg='#888888'
        )
        self.file_label.pack(side=tk.LEFT, padx=20)
        
        # Main content area
        content_frame = tk.Frame(self.root, bg='#1e1e1e')
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Video display
        video_frame = tk.Frame(content_frame, bg='#2d2d2d', relief=tk.SUNKEN, bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.video_label = tk.Label(
            video_frame,
            text="Video will appear here\n\nSelect a workout video or use webcam to begin",
            font=("Arial", 14),
            bg='#2d2d2d',
            fg='#666666',
            width=60,
            height=20
        )
        self.video_label.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        
        # Stats panel
        stats_frame = tk.Frame(content_frame, bg='#2d2d2d', width=300, relief=tk.SUNKEN, bd=2)
        stats_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        stats_frame.pack_propagate(False)
        
        stats_title = tk.Label(
            stats_frame,
            text="📊 Statistics",
            font=("Arial", 16, "bold"),
            bg='#2d2d2d',
            fg='#00ff00'
        )
        stats_title.pack(pady=20)
        
        # Exercise info
        self.exercise_label = tk.Label(
            stats_frame,
            text="Exercise: --",
            font=("Arial", 14, "bold"),
            bg='#2d2d2d',
            fg='#ffffff'
        )
        self.exercise_label.pack(pady=10)
        
        # Rep counter (large display)
        rep_frame = tk.Frame(stats_frame, bg='#3d3d3d', relief=tk.RAISED, bd=3)
        rep_frame.pack(pady=20, padx=20, fill=tk.X)
        
        tk.Label(
            rep_frame,
            text="Repetitions",
            font=("Arial", 12),
            bg='#3d3d3d',
            fg='#888888'
        ).pack(pady=5)
        
        self.rep_label = tk.Label(
            rep_frame,
            text="0",
            font=("Arial", 48, "bold"),
            bg='#3d3d3d',
            fg='#00ff00'
        )
        self.rep_label.pack(pady=10)
        
        # State indicator
        state_frame = tk.Frame(stats_frame, bg='#3d3d3d', relief=tk.RAISED, bd=3)
        state_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(
            state_frame,
            text="State",
            font=("Arial", 12),
            bg='#3d3d3d',
            fg='#888888'
        ).pack(pady=5)
        
        self.state_label = tk.Label(
            state_frame,
            text="--",
            font=("Arial", 24, "bold"),
            bg='#3d3d3d',
            fg='#ffaa00'
        )
        self.state_label.pack(pady=10)
        
        # Angle display
        angle_frame = tk.Frame(stats_frame, bg='#3d3d3d', relief=tk.RAISED, bd=3)
        angle_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(
            angle_frame,
            text="Joint Angle",
            font=("Arial", 12),
            bg='#3d3d3d',
            fg='#888888'
        ).pack(pady=5)
        
        self.angle_label = tk.Label(
            angle_frame,
            text="-- °",
            font=("Arial", 20, "bold"),
            bg='#3d3d3d',
            fg='#ffffff'
        )
        self.angle_label.pack(pady=10)
        
        # Progress bar
        progress_frame = tk.Frame(stats_frame, bg='#2d2d2d')
        progress_frame.pack(pady=20, padx=20, fill=tk.X)
        
        tk.Label(
            progress_frame,
            text="Progress",
            font=("Arial", 10),
            bg='#2d2d2d',
            fg='#888888'
        ).pack()
        
        self.progress = ttk.Progressbar(
            progress_frame,
            mode='determinate',
            length=250
        )
        self.progress.pack(pady=5)
        
        self.progress_label = tk.Label(
            progress_frame,
            text="0%",
            font=("Arial", 10),
            bg='#2d2d2d',
            fg='#888888'
        )
        self.progress_label.pack()
        
        # Status bar
        self.status_label = tk.Label(
            self.root,
            text="Ready",
            font=("Arial", 10),
            bg='#2d2d2d',
            fg='#00ff00',
            anchor=tk.W,
            padx=10
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
    
    def select_video(self):
        """Open file dialog to select video."""
        file_path = filedialog.askopenfilename(
            title="Select Workout Video",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
                ("All Files", "*.*")
            ]
        )
        
        if file_path:
            self.video_path = file_path
            self.is_webcam = False
            filename = file_path.split('/')[-1]
            self.file_label.config(text=f"Selected: {filename}")
            self.start_btn.config(state=tk.NORMAL)
            self.status_label.config(text=f"Video loaded: {filename}")
    
    def use_webcam(self):
        """Set up webcam as input source."""
        self.video_path = None
        self.is_webcam = True
        self.file_label.config(text="Using: Webcam")
        self.start_btn.config(state=tk.NORMAL)
        self.status_label.config(text="Webcam ready")
    
    def start_processing(self):
        """Start processing the video or webcam."""
        if not self.video_path and not self.is_webcam:
            messagebox.showwarning("No Input", "Please select a video file or use webcam.")
            return
        
        self.is_processing = True
        self.select_btn.config(state=tk.DISABLED)
        self.webcam_btn.config(state=tk.DISABLED)
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        
        # Get selected exercise
        selected_exercise = self.exercise_var.get()
        exercise_names = {
            'biceps': 'Biceps',
            'pushup': 'Pushup',
            'deadlift': 'Deadlift'
        }
        
        # Reset stats
        self.exercise_label.config(text=f"Exercise: {exercise_names[selected_exercise]}")
        self.rep_label.config(text="0")
        self.state_label.config(text="--")
        self.angle_label.config(text="-- °")
        self.detection_complete = True
        self.detected_exercise = selected_exercise
        self.exercise_tracker = ExerciseTracker(selected_exercise)
        
        # Start processing in a separate thread
        if self.is_webcam:
            thread = threading.Thread(target=self.process_webcam, daemon=True)
        else:
            thread = threading.Thread(target=self.process_video, daemon=True)
        thread.start()
    
    def stop_processing(self):
        """Stop processing the video or webcam."""
        self.is_processing = False
        self.root.after(100, self._cleanup_after_stop)
    
    def _cleanup_after_stop(self):
        """Cleanup after stopping."""
        try:
            self.select_btn.config(state=tk.NORMAL)
            self.webcam_btn.config(state=tk.NORMAL)
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.status_label.config(text="Stopped")
            
            if self.cap:
                self.cap.release()
                self.cap = None
            if self.pose_estimator:
                self.pose_estimator.release()
                self.pose_estimator = None
        except:
            pass
    
    def process_webcam(self):
        """Process webcam feed in real-time."""
        try:
            self.cap = cv2.VideoCapture(0)  # 0 for default webcam
            
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open webcam.")
                self.stop_processing()
                return
            
            # Get webcam properties
            frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Initialize models
            self.pose_estimator = PoseEstimator(model_complexity=1)
            
            self.status_label.config(text=f"Webcam Active: {frame_width}x{frame_height}")
            
            frame_count = 0
            import time
            
            while self.is_processing and self.cap.isOpened():
                if not self.is_processing:
                    break
                    
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect pose
                results, _ = self.pose_estimator.detect_pose(frame)
                landmarks = self.pose_estimator.extract_landmarks(results)
                
                # Track exercise and count reps
                angle = None
                state = "--"
                rep_count = 0
                
                if self.detection_complete and self.exercise_tracker:
                    angle, state, rep_count = self.exercise_tracker.update(
                        landmarks, frame_width, frame_height, self.pose_estimator
                    )
                    
                    # Update stats
                    self.root.after(0, lambda r=rep_count: self.rep_label.config(text=str(r)))
                    self.root.after(0, lambda s=state: self.state_label.config(
                        text=s.upper(),
                        fg='#00ff00' if s == 'up' else '#ffaa00'
                    ))
                    if angle:
                        self.root.after(0, lambda a=angle: self.angle_label.config(text=f"{int(a)}°"))
                
                # Draw landmarks and skeleton
                frame = self.pose_estimator.draw_landmarks(frame, results)
                
                # Add text overlay
                self._draw_overlay_webcam(frame, angle, state, rep_count)
                
                # No progress bar for webcam (continuous stream)
                self.root.after(0, lambda: self.progress.config(value=0))
                self.root.after(0, lambda: self.progress_label.config(text="Live"))
                
                # Display frame
                self.display_frame(frame)
                
                try:
                    self.root.update()
                except:
                    break
                    
                if not self.is_processing:
                    break
                
                time.sleep(0.016)  # ~60 FPS
            
            self.stop_processing()
            
        except Exception as e:
            try:
                messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
            except:
                print(f"Error: {str(e)}")
            self.stop_processing()
    
    def process_video(self):
        """Process video and update display in real-time."""
        try:
            self.cap = cv2.VideoCapture(self.video_path)
            
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open video file.")
                self.stop_processing()
                return
            
            # Get video properties
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Initialize models
            self.pose_estimator = PoseEstimator(model_complexity=1)
            
            self.status_label.config(text=f"Processing: {frame_width}x{frame_height} @ 60fps (Display)")
            
            frame_count = 0
            display_fps = 60
            delay = int(1000 / display_fps)
            
            import time
            
            while self.is_processing and self.cap.isOpened():
                if not self.is_processing:
                    break
                    
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect pose
                results, _ = self.pose_estimator.detect_pose(frame)
                landmarks = self.pose_estimator.extract_landmarks(results)
                
                # Track exercise and count reps
                angle = None
                state = "--"
                rep_count = 0
                
                if self.detection_complete and self.exercise_tracker:
                    angle, state, rep_count = self.exercise_tracker.update(
                        landmarks, frame_width, frame_height, self.pose_estimator
                    )
                    
                    # Update stats
                    self.root.after(0, lambda r=rep_count: self.rep_label.config(text=str(r)))
                    self.root.after(0, lambda s=state: self.state_label.config(
                        text=s.upper(),
                        fg='#00ff00' if s == 'up' else '#ffaa00'
                    ))
                    if angle:
                        self.root.after(0, lambda a=angle: self.angle_label.config(text=f"{int(a)}°"))
                
                # Draw landmarks and skeleton
                frame = self.pose_estimator.draw_landmarks(frame, results)
                
                # Add text overlay
                self._draw_overlay(frame, angle, state, rep_count, frame_count, total_frames)
                
                # Update progress
                progress_pct = (frame_count / total_frames) * 100
                self.root.after(0, lambda p=progress_pct: self.progress.config(value=p))
                self.root.after(0, lambda p=progress_pct: self.progress_label.config(text=f"{p:.1f}%"))
                
                # Display frame
                self.display_frame(frame)
                
                try:
                    self.root.update()
                except:
                    break
                    
                if not self.is_processing:
                    break
                    
                time.sleep(delay / 1000.0)
            
            # Processing complete
            if self.is_processing:
                final_reps = self.exercise_tracker.rep_count if self.exercise_tracker else 0
                try:
                    messagebox.showinfo(
                        "Complete",
                        f"Processing complete!\n\nExercise: {self.exercise_tracker.get_exercise_name() if self.exercise_tracker else 'Unknown'}\nTotal Reps: {final_reps}"
                    )
                except:
                    pass
            
            self.stop_processing()
            
        except Exception as e:
            try:
                messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
            except:
                print(f"Error: {str(e)}")
            self.stop_processing()
    
    def _draw_overlay(self, frame, angle, state, rep_count, frame_count, total_frames):
        """Draw information overlay on frame (for video files)."""
        height, width = frame.shape[:2]
        
        # Small info box at top
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 255, 0), 2)
        
        if self.exercise_tracker:
            cv2.putText(frame, f"Reps: {rep_count}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"State: {state.upper()}", (20, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "Processing...", (20, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    def _draw_overlay_webcam(self, frame, angle, state, rep_count):
        """Draw information overlay on frame (for webcam)."""
        height, width = frame.shape[:2]
        
        # Small info box at top
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 255, 0), 2)
        
        if self.exercise_tracker:
            cv2.putText(frame, f"Reps: {rep_count}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"State: {state.upper()}", (20, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Add "LIVE" indicator
        cv2.circle(frame, (width - 80, 30), 8, (0, 0, 255), -1)
        cv2.putText(frame, "LIVE", (width - 65, 38),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    def display_frame(self, frame):
        """Display frame in the GUI with high quality."""
        try:
            # Resize frame to fit display area with high-quality interpolation
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Calculate aspect ratio
            height, width = frame_rgb.shape[:2]
            max_width = 800
            max_height = 600
            
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # Use LANCZOS for high-quality resizing
            frame_resized = cv2.resize(frame_rgb, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
            
            # Convert to ImageTk
            img = Image.fromarray(frame_resized)
            imgtk = ImageTk.PhotoImage(image=img)
            
            # Update label
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk, text="")
        except Exception as e:
            pass
    
    def on_closing(self):
        """Handle window closing."""
        self.is_processing = False
        try:
            if self.cap:
                self.cap.release()
        except:
            pass
        try:
            if self.pose_estimator:
                self.pose_estimator.release()
        except:
            pass
        try:
            self.root.quit()
        except:
            pass
        try:
            self.root.destroy()
        except:
            pass

def main():
    """Main entry point for GUI application."""
    root = tk.Tk()
    app = FitnessTrackerGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()