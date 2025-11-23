import cv2
import mediapipe as mp
import numpy as np
import sys

def calculate_mouth_aspect_ratio(landmarks, mouth_indices):
    """
    Calculate the Mouth Aspect Ratio (MAR) using facial landmarks.
    
    Mouth indices for MediaPipe Face Mesh:
    - Upper lip: 13, 14
    - Lower lip: 13, 14  
    - Corners: 61, 291
    """
    # Get mouth landmark points
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    
    # Calculate vertical distance (mouth height)
    vertical_dist = np.sqrt(
        (upper_lip.x - lower_lip.x)**2 + 
        (upper_lip.y - lower_lip.y)**2
    )
    
    # Calculate horizontal distance (mouth width)
    horizontal_dist = np.sqrt(
        (left_corner.x - right_corner.x)**2 + 
        (left_corner.y - right_corner.y)**2
    )
    
    # Calculate MAR
    if horizontal_dist > 0:
        mar = vertical_dist / horizontal_dist
    else:
        mar = 0
    
    return mar

def detect_mouth_mediapipe():
    """
    Real-time mouth open/closed detection using MediaPipe Face Mesh.
    Press 'q' to quit the application.
    """
    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access the camera.")
        sys.exit(1)
    
    # Threshold for mouth open detection
    MAR_THRESHOLD = 0.05  # Adjust this value based on testing
    
    print("Mouth detection started (using MediaPipe). Press 'q' to quit.")
    print(f"MAR Threshold: {MAR_THRESHOLD}")
    print("Tip: Adjust MAR_THRESHOLD in the code if detection is too sensitive/insensitive")
    
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame from camera.")
                break
            
            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            results = face_mesh.process(rgb_frame)
            
            mouth_status = "No face detected"
            mar_value = 0.0
            color = (255, 255, 255)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Draw face mesh (optional - comment out if too cluttered)
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_LIPS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                    )
                    
                    # Calculate MAR
                    mar_value = calculate_mouth_aspect_ratio(
                        face_landmarks.landmark, 
                        mouth_indices=None
                    )
                    
                    # Determine mouth status
                    if mar_value > MAR_THRESHOLD:
                        mouth_status = "MOUTH OPEN"
                        color = (0, 0, 255)  # Red
                    else:
                        mouth_status = "MOUTH CLOSED"
                        color = (0, 255, 0)  # Green
                    
                    # Draw mouth landmarks specifically
                    h, w = frame.shape[:2]
                    
                    # Key mouth points
                    mouth_points = [61, 291, 13, 14, 78, 308, 82, 312]
                    
                    for idx in mouth_points:
                        landmark = face_landmarks.landmark[idx]
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            
            # Display status on screen
            cv2.putText(frame, mouth_status, (10, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"MAR: {mar_value:.4f}", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Threshold: {MAR_THRESHOLD}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Display the frame
            cv2.imshow('Mouth Detection (MediaPipe) - Press Q to Quit', frame)
            
            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Mouth detection stopped.")

if __name__ == "__main__":
    try:
        detect_mouth_mediapipe()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure MediaPipe is installed:")
        print("  pip install mediapipe")
        print("\nOr use the alternative script: mouth_detection_simple.py")