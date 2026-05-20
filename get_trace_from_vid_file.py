# Yannick Benezeth - yannick.benezeth@u-bourgogne.fr
# M1 Vibot - Univ Bourgogne

import argparse
import os
import time
import cv2 
import numpy as np
from scipy.io import savemat 


def get_trace_from_vid_file(vid_folder, out_folder, verbose):
    print(f"Call get_trace_from_vid_file():")
    print(f"  VIDFOLDER: {vid_folder}")
    print(f"  OUTFOLDER: {out_folder}")
    print(f"  VERBOSE: {verbose}")

    start_time_func = time.time()

    vid_file_name = 'vid.avi' # Default video file name
    out_file_name = 'rgbTraces.mat' # Output file name

    vid_full_path = os.path.join(vid_folder, vid_file_name)
    out_full_path = os.path.join(out_folder, out_file_name)

    # Check if output file already exists
    if os.path.exists(out_full_path):
        print(f'rgbTraces file exists ({out_full_path}), skipping getTraceFromVidFile()...')
        return

    haar_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    if not os.path.exists(haar_cascade_path):
         print(f"Error: Haar Cascade file not found at {haar_cascade_path}")
         return

    face_detector = cv2.CascadeClassifier(haar_cascade_path)

    # KLT Point Tracker parameters
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    # ShiTomasi corner detection parameters
    feature_params = dict(maxCorners=100,
                          qualityLevel=0.3,
                          minDistance=7,
                          blockSize=7)

    # Video Handler
    vid_obj = cv2.VideoCapture(vid_full_path)
    if not vid_obj.isOpened():
        print(f"Error: Could not open video file: {vid_full_path}")
        return

    fps = vid_obj.get(cv2.CAP_PROP_FPS)
    nb_frame = vid_obj.get(cv2.CAP_PROP_FRAME_COUNT)
    
    rgb_traces = np.zeros((4, int(nb_frame))) # Store R, G, B, timestamp(ms)

    # Tracking variables
    old_gray = None
    p0 = None
    bbox = None # Current bounding box [x, y, w, h]
    bbox_points = None # Corners of the bounding box for transformation

    n = 0 # Frame counter
    start_time_loop = time.time()

    while True:
        ret, frame = vid_obj.read()
        if not ret:
            break # End of video

        frame_copy = frame.copy() # Keep original for ROI extraction
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Face localisation: Detection then Tracking
        if p0 is None or len(p0) < 10:
            # --- Detection mode ---
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

            if len(faces) > 0:
                print(f'\nFrame {n}: Face detection')
                # Select the first (often largest/most prominent) face
                x, y, w, h = faces[0]
                bbox = (x, y, w, h)

                # Adjust bounding box (similar to MATLAB scaling/offset)
                scaleX = 1.0
                scaleY = 1.5
                offsetX = 0.0
                offsetY = -0.1 # Adjusted slightly to match MATLAB's apparent intent (more forehead)
                bx = max(0, bbox[0] + bbox[2] * (offsetX + (1 - scaleX) / 2))
                by = max(0, bbox[1] + bbox[3] * (offsetY + (1 - scaleY) / 2))
                bw = bbox[2] * scaleX
                bh = bbox[3] * scaleY
                bbox = tuple(map(int, (bx, by, bw, bh))) # Ensure integer coordinates

                # Initialize tracker with points in the detected ROI
                x, y, w, h = bbox
                roi_gray = gray[y:y+h, x:x+w]
                p0 = cv2.goodFeaturesToTrack(roi_gray, mask=None, **feature_params)

                if p0 is not None:
                    # Translate points to full image coordinates
                    p0[:, 0, 0] = p0[:, 0, 0] + x
                    p0[:, 0, 1] = p0[:, 0, 1] + y
                    print(f'Frame {n}: Initialized tracker with {len(p0)} points.')

                    # Define bbox corners for potential transformation later
                    bbox_points = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=float)
                else:
                    print(f'Frame {n}: No good features found for tracking.')
                    bbox = None # Reset bbox if no points found

            else:
                print(f'Frame {n}: No face detected.')
                p0 = None # Ensure we stay in detection mode
                bbox = None

        else:
            # --- Tracking mode ---
            p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None, **lk_params)

            # Select good points
            good_new = p1[st == 1]
            good_old = p0[st == 1]

            num_pts = len(good_new)

            if num_pts >= 10:
                # Estimate transformation (similarity = rotation + translation + scaling)
                # Using estimateAffinePartial2D for similarity approximation in OpenCV
                # It returns a 2x3 matrix
                xform, inliers = cv2.estimateAffinePartial2D(good_old, good_new)

                if xform is not None:
                    # Apply the transformation to the bounding box corners
                    # Reshape bbox_points to (N, 1, 2) for transform
                    bbox_points_reshaped = bbox_points.reshape(-1, 1, 2)
                    transformed_points = cv2.transform(bbox_points_reshaped, xform)

                    # Update bbox based on transformed points
                    min_coords = np.min(transformed_points, axis=0).flatten()
                    max_coords = np.max(transformed_points, axis=0).flatten()
                    x = int(min_coords[0])
                    y = int(min_coords[1])
                    w = int(max_coords[0] - x)
                    h = int(max_coords[1] - y)
                    bbox = (x, y, w, h)
                    bbox_points = transformed_points.reshape(-1, 2) # Store updated corners

                    # Update points for next frame
                    p0 = good_new.reshape(-1, 1, 2)

                    # --- Visualization (Tracking) ---
                    if verbose >= 1:
                        # Draw bounding box polygon
                        pts = np.int32(bbox_points.reshape(-1, 2))
                        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                        # Draw tracked points
                        for i, pt in enumerate(p0):
                            x_pt, y_pt = map(int, pt.ravel())
                            cv2.circle(frame, (x_pt, y_pt), 3, (0, 0, 255), -1)

                else:
                    # Transform estimation failed, fallback to detection
                    print(f'Frame {n}: Transform estimation failed, falling back to detection.')
                    p0 = None
                    bbox = None
            else:
                # Not enough points, fallback to detection
                print(f'Frame {n}: Lost track (points < 10), falling back to detection.')
                p0 = None
                bbox = None

        #  Extract RGB value if face/ROI is found
        avg = np.zeros(3) # Default to black if no ROI
        if bbox is not None:
            x, y, w, h = bbox
            # Ensure ROI coordinates are valid
            x, y = max(0, x), max(0, y)
            img_roi = frame_copy[y:min(y+h, frame_copy.shape[0]), x:min(x+w, frame_copy.shape[1])]

            if img_roi.size > 0: # Check if ROI is valid
                # --- Average over entire face ROI ---
                # Calculate mean RGB directly
                avg_bgr = np.mean(img_roi, axis=(0, 1))
                avg = np.array([avg_bgr[2], avg_bgr[1], avg_bgr[0]]) # Convert BGR to RGB order
            else:
                 print(f"Frame {n}: Invalid ROI extracted.")
                 avg = np.zeros(3) # Black if ROI is empty
        else:
            avg = np.zeros(3) # Black if no face detected

        #Store RGB traces and timestamp 
        time_ms = vid_obj.get(cv2.CAP_PROP_POS_MSEC)
        rgb_traces[0:3, n] = avg
        rgb_traces[3, n] = time_ms
       
        #  Verbose output and visualization 
        if verbose >= 1 and n % 50 == 0:
            current_time_loop = time.time()
            elapsed = current_time_loop - start_time_loop
            fps_proc = (n + 1) / elapsed if elapsed > 0 else 0
            print(f'\nProcessed frame {n+1}/{int(nb_frame) }')

            # Show detection/tracking frame
            if bbox is not None and verbose == 1: # Only draw final bbox if verbose is 1
                 x,y,w,h = bbox
                 cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
            cv2.imshow('Frame', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'): # Exit on ESC or Q
                break
        
        elif verbose == 0 and n % 50 == 0:
            print('.', end='', flush=True)


        # Update old frame and points
        old_gray = gray.copy()
        # p0 is updated inside the tracking loop

        n += 1 # Increment frame counter

    #Cleanup and Save
    vid_obj.release()
    cv2.destroyAllWindows()

    # Trim unused pre-allocated space in rgb_traces
    rgb_traces = rgb_traces[:, :n]

    # Save results as .mat file
    savemat(out_full_path, {'rgbTraces': rgb_traces}) # Save with variable name 'rgbTraces'

    end_time_func = time.time()
    print('\n')
    print(f'Saved RGB traces to: {out_full_path}')
    print(f'get_trace_from_vid_file done in {round(end_time_func - start_time_func)} seconds')






    

