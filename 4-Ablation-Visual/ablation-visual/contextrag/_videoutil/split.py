import os
import time
import shutil
import numpy as np
from tqdm import tqdm
from pathlib import Path
import logging
import imageio
from moviepy import VideoFileClip
from scenedetect import detect, ContentDetector, AdaptiveDetector
import math

def saving_all_segments(
    video_segment_cache_path,
    video_path,
    segment_index2name,
    segment_times_info,
    error_queue,
    video_output_format='mp4',
    audio_output_format='mp3',
    frame_output_format='jpg',
    save_video=True,
    save_audio=True,
    save_frames=True,
):
    """
    Optimized function that processes video once and extracts all required segments
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(video_segment_cache_path, exist_ok=True)
        video = VideoFileClip(video_path)
        for index in tqdm(segment_index2name, desc="Processing segments"):
            start = segment_times_info[index]["time_stamp"][0]
            end = segment_times_info[index]["time_stamp"][1]
            segment_name = segment_index2name[index]
            subvideo = video.subclipped(start,end)


            # Save video segment
            if save_video:
                video_file = f'{segment_name}.{video_output_format}'
                video_path_out = os.path.join(video_segment_cache_path, video_file)
                subvideo.write_videofile(
                    video_path_out,
                    codec='libx264',
                    logger=None
                )
            
            # Save audio segment
            if save_audio and subvideo.audio is not None:
                audio_file = f'{segment_name}.{audio_output_format}'
                audio_path_out = os.path.join(video_segment_cache_path, audio_file)
                subvideo.audio.write_audiofile(
                    audio_path_out,
                    codec='mp3' if audio_output_format == 'mp3' else None,
                    logger=None
                )
            
            # Save frame segments
            if save_frames and "frame_times" in segment_times_info[index]:
                for frame_time in segment_times_info[index]["frame_times"]:
                    # Calculate relative time within the subvideo
                    relative_frame_time = frame_time - start
                    # Ensure frame_time is within the subvideo duration
                    if 0 <= relative_frame_time <= subvideo.duration:
                        frame_data = subvideo.get_frame(relative_frame_time)
                        formatted_time = "{:.2f}".format(frame_time)
                        frame_file = f'{formatted_time}.{frame_output_format}'
                        frame_path = os.path.join(video_segment_cache_path, segment_name, frame_file)
                        os.makedirs(os.path.join(video_segment_cache_path, segment_name), exist_ok=True)
                        imageio.imwrite(frame_path, frame_data)
                                             
    except Exception as e:
        error_queue.put(f"Error in saving_all_segments: {str(e)}")
        raise RuntimeError(f"Error in saving_all_segments: {str(e)}")


def split_video(
    asr_model,
    video_path,
    working_dir,
    threshold=30.0,  # Scene detection sensitivity (lower = more sensitive)
):
    """
    Split video into segments based on scene detection and audio timestamps.
    """
    logging.info("Video scene detect segment processing...")
    unique_timestamp = str(int(time.time() * 1000))
    
    # Create working directory if it doesn't exist
    os.makedirs(working_dir, exist_ok=True)
    
    # Detect scenes using PySceneDetect
    scene_list = detect(
        video_path, 
       AdaptiveDetector(
            # adaptive_threshold=3.0,     # 背景模型敏感度（默认3.0，越小越敏感）
            # min_content_val=15.0,       # 内容变化最小阈值（避免噪声触发）
            min_scene_len=5,           # 最小场景长度
            # weights=(1.0, 1.0, 1.0),   # RGB通道权重
            # luma_only=False
        )
    )

    segment_index = 0
    segment_index2name = {}
    segment_times_info = {}
    
    video = VideoFileClip(video_path)
    
    segments_data = audio_transcript_seg(
        scene_list,
        asr_model, 
        video.audio, 
        working_dir
    )
    
    for i, (seg_start, seg_end) in enumerate(
        zip(segments_data['start_time'], segments_data['end_time'])
    ):
        # Adjust times to original video timeline
        absolute_start = round(seg_start, 1)
        absolute_end = round(seg_end, 1)
        
        logging.debug(f"Split time: {absolute_start:.2f}s - {absolute_end:.2f}s")
        
        # Create unique segment name
        segment_name = f"{unique_timestamp}-{segment_index}-{absolute_start:.2f}-{absolute_end:.2f}"
        segment_index2name[segment_index] = segment_name
        
        # Calculate frame extraction times 
        frame_times = np.arange(absolute_start, absolute_end, 0.3)
        frame_times = np.round(frame_times, 2)
        
        # Store segment information
        segment_times_info[segment_index] = {
            "frame_times": frame_times.tolist(),
            "caption": [],
            "transcript": segments_data['transcripts'].get(i, ""),
            "time_stamp": (max(0, absolute_start), min(absolute_end, video.duration))
        }
        segment_index += 1
    
    # Clean up the main video clip
    video.close()
    return segment_index2name, segment_times_info


def audio_transcript_seg(scene_list, asr_model, audio_segment, working_dir):
    """
    Process audio segment to extract transcriptions with timestamps and create 30-second segments.
    """
    # Save audio to temporary file for processing
    temp_audio_path = os.path.join(working_dir, f"temp_transcript_audio_{int(time.time() * 1000)}.wav")
    logging.info("Audio transcript segment processing...")
    
    try:
        # Save whole scene audio segment to file
        audio_segment.write_audiofile(
            temp_audio_path,
            logger=None
        )
        
        # Transcribe audio
        segments, info = asr_model.transcribe(temp_audio_path)
        
        # Process segments
        transcript_segments = []
        for segment in segments:
            transcript_segments.append({
                'start': segment.start,
                'end': segment.end,
                'text': segment.text.strip()
            })
        
        # Merge segments and handle repetitions
        non_repeti_seg = clean_repetitive_segments(transcript_segments)
        
        # Create 30-second segments from scene list
        scene_30s_segments_times = []
        if non_repeti_seg:
            scene_30s_segments_times = create_second_segments(scene_list, seg_time=30)
        
        
        # Match transcripts to 30-second segments
        final_seg = []
        for end_index in range(1, len(scene_30s_segments_times)):
            scene_start = scene_30s_segments_times[end_index-1]
            scene_end = scene_30s_segments_times[end_index]
            final_text = ''
            # print(f"Segment {end_index-1}: {scene_start:.2f} -> {scene_end:.2f} (duration: {scene_end-scene_start:.2f}s)")
            
            for trans_seg in non_repeti_seg:
                trans_start = trans_seg['start']
                trans_end = trans_seg['end']
                
                # Check if transcript segment overlaps with scene segment
                if (trans_start < scene_end and trans_end > scene_start):
                    final_text += ' ' + trans_seg['text']
                elif trans_start >= scene_end:
                    break
            
            final_seg.append({
                'start': scene_start,
                'end': scene_end,
                'text': final_text.strip()
            })
        
        # Prepare return data structure
        return_data = {
            'start_time': [seg['start'] for seg in final_seg],
            'end_time': [seg['end'] for seg in final_seg],
            'transcripts': {i: seg['text'] for i, seg in enumerate(final_seg)}
        }
        
        return return_data
            
    except Exception as e:
        logging.error(f"Error in audio_transcript_seg: {str(e)}")
        # Return empty structure on error
        return {
            'start_time': [],
            'end_time': [],
            'transcripts': {}
        }
    
    finally:
        # Clean up temporary file
        if os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except Exception as e:
                logging.warning(f"Could not remove temp file {temp_audio_path}: {e}")


def clean_repetitive_segments(processed_segments):
    """
    Merge segments with repetitive text according to specific rules.
    
    Rules:
    - Single occurrence: keep as is
    - Two repetitions: keep both
    - More than two: keep first, merge rest with empty text
    """
    if not processed_segments:
        return []
    
    cleaned_segments = []
    pre_segment = ''
    
    for i, segment in enumerate(processed_segments):
        current_text = segment['text']
        
        # Clear text if it's a repetition
        if current_text.lower() == pre_segment.lower():
            current_text = ''
        
        current_start = segment['start']
        current_end = segment['end']
        
        cleaned_segments.append({
            'start': round(current_start, 2),
            'end': round(current_end, 2),
            'text': current_text,
            'duration': round(current_end - current_start, 2)
        })
        
        # Update previous segment text only if current text is not empty
        if segment['text']:
            pre_segment = segment['text']
    
    return cleaned_segments


def create_second_segments(scene_list, seg_time=30, min_clip=10):
    """
    Create segments of specified duration from scene list.
    
    Args:
        scene_list: List of (start_time, end_time) tuples
        seg_time: Target segment duration in seconds
        min_clip: Minimum clip duration in seconds
    
    Returns:
        List of time points for segment boundaries
    """
    if not scene_list:
        return []
    
    # Get the end time of the video
    video_end_time = scene_list[-1][1].get_seconds() if hasattr(scene_list[-1][1], 'get_seconds') else scene_list[-1][1]
    
    # Extract all split times and add video end time
    split_times = [scene[0].get_seconds() if hasattr(scene[0], 'get_seconds') else scene[0] 
                   for scene in scene_list]
    split_times.append(video_end_time)
    
    # Remove duplicates and sort
    split_times = sorted(list(set(split_times)))
    
    new_split_times = []
    
    for i in range(len(split_times) - 1):
        start_time = split_times[i]
        end_time = split_times[i + 1]
        duration = end_time - start_time
        
        if duration > seg_time:
            # Create sub-segments of seg_time duration
            sub_split_times = list(np.arange(start_time, end_time, seg_time))
            sub_split_times.append(end_time)
            
            # Check if the last segment is too short
            if len(sub_split_times) > 2:
                last_duration = sub_split_times[-1] - sub_split_times[-2]
                if last_duration < min_clip:
                    # Merge the last segment with the previous one
                    sub_split_times.pop(-2)
            
            # Add all sub-segment start times except the last (which is end_time)
            new_split_times.extend(sub_split_times[:-1])
        else:
            # Keep the original split time
            new_split_times.append(round(start_time,2))
    
    # Add the final end time
    new_split_times.append(video_end_time)
    
    new_split_times = optimize_timestamps(new_split_times, target_duration=30.0, min_clip=10.0)
    
    # Remove duplicates and sort
    new_split_times = sorted(list(set(new_split_times)))
    return new_split_times

def optimize_timestamps(timestamps, target_duration=30.0, min_clip=10.0):
    """
    Optimize the timestamp list so that the difference between adjacent timestamps (that is, video duration) is as close as possible to the target_duration and the minimal length of duration of every sub video clip is min_clip
    timestamps is a split time list like:[0.0, 4.73, 8.46, 10.16, 15.7, 19.56, 24.033, 31.7, 32.26, 33.53, 40.46] 
    """
    if len(timestamps) < 2:
        return timestamps.copy()
    
    # Sort timestamps to ensure proper order
    timestamps = sorted(timestamps)
    new_timestamps = [timestamps[0]]  # Always keep the first timestamp
    
    i = 0
    while i < len(timestamps) - 1:
        current_start = new_timestamps[-1]
        
        # Look ahead to find the best segment ending
        best_end = timestamps[i + 1]
        best_duration = timestamps[i + 1] - current_start
        best_score = float('inf')
        
        # Try different ending points to find the optimal duration
        j = i + 1
        while j < len(timestamps):
            duration = timestamps[j] - current_start
            
            # Skip if duration is less than minimum clip length
            if duration < min_clip:
                j += 1
                continue
            
            # Calculate how close this duration is to target
            score = abs(duration - target_duration)
            
            # If this is closer to target and meets minimum requirements, use it
            if score < best_score:
                best_score = score
                best_end = timestamps[j]
                best_duration = duration
            
            # If we've exceeded a reasonable multiple of target duration, stop looking
            if duration > target_duration * 1.5:
                break
                
            j += 1
        
        # If the best duration found is still less than min_clip, 
        # we need to extend to meet minimum requirements
        if best_duration < min_clip:
            # Find the first timestamp that gives us at least min_clip duration
            for k in range(i + 1, len(timestamps)):
                if timestamps[k] - current_start >= min_clip:
                    best_end = timestamps[k]
                    break
            else:
                # If no timestamp satisfies min_clip, use the last one
                best_end = timestamps[-1]
        
        # Add the optimized endpoint
        new_timestamps.append(best_end)
        
        # Find the index of the chosen endpoint to continue from there
        i = timestamps.index(best_end)
        
        # If we've reached the last timestamp, break
        if i >= len(timestamps) - 1:
            break
    
    # Ensure we end with the original last timestamp
    if new_timestamps[-1] != timestamps[-1]:
        new_timestamps.append(timestamps[-1])
    
    return new_timestamps
