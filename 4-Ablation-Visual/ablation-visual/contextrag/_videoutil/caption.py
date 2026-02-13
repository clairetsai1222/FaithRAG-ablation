import os
import torch
import numpy as np
import asyncio
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from moviepy.video.io.VideoFileClip import VideoFileClip
from .._llm import qwen2_5vl_request
from .._utils import base64_encode_video, process_segment_caption
import base64
from io import BytesIO
import re

# Improved prompt with better JSON generation instructions
query_caption_prompt_form1 = """You are a video analysis expert. Given a video transcript, you must create a detailed caption and extract relevant keywords.

VIDEO TRANSCRIPT:
{segment_transcript}

TARGET KEYWORDS:
{keywords}

INSTRUCTIONS:
1. Write a detailed caption describing the video's visual elements related to the TARGET KEYWORDS
2. Include relevant transcript content if it relates to the TARGET KEYWORDS
3. Select keywords **ONLY** from the TARGET KEYWORDS list. Choose keywards that are clearly reflected in your caption.
4. Output MUST be valid JSON format with no additional text

CRITICAL: Your response must be EXACTLY in this JSON format with no extra text before or after:
OUTPUT FORMAT:
{{
  "caption": "Your detailed video description here",
  "relevant_keywords": ["keyword1", "keyword2"]
}}

Remember:
- **Keep keywords in relevant_keywords must choose from TARGET KEYWORDS only**
- The chosen keywords should not be repeated.
- No trailing commas
- No additional text outside the JSON
- Ensure caption supports each selected keyword
"""


query_caption_prompt_form2 = """--- GOAL ---
You are given a transcript from a video segment:
{segment_transcript}

Your tasks are:
1. Write a detailed caption describing the video's visual elements related to {keywords}. Consider include relevant transcript content about {keywords}.
2. From the provided **{keywords}** list, extract only the **strictly relevant keywords that are clearly reflected in your caption**.

--- OUTPUT FORMAT ---
RESPOND WITH VALID JSON ONLY:
{{
  "caption": "<Detailed video description>",
  "relevant_keywords": ["<Keyword1>", "<Keyword2>", ...]
}}
NO TEXT OUTSIDE JSON.

--- GUIDELINES ---
- The "relevant_keywords" must:
  - Be selected **only** from the provided **{keywords}** list.
  - Be **explicitly supported** by the content of the caption.
- Do not include any unrelated or overly broad/general keywords.
- Keep the output **focused, specific, and directly informative**.
"""

# Alternative more explicit prompt for stubborn models
query_caption_prompt_form3 = """<task>
Analyze the video transcript and generate a JSON response.

<transcript>
{segment_transcript}
</transcript>

<available_keywords>
{keywords}
</available_keywords>


Valid JSON only. No explanations, no markdown, no additional text.
Structure:
<output_format>
{{
  "caption": "detailed description",
  "relevant_keywords": ["keyword1", "keyword2"]
}}
</output_format>

<rules>
1. Caption: Describe video visuals related to available keywords
2. Keywords: Select ONLY from available_keywords list
3. Keywords: Must be supported by the caption content
4. Format: Valid JSON with double quotes
5. Output: JSON only, nothing else
</rules>
"""

single_frame_query_template = """
You are given a video frame sampled from a video and an optional audio transcript.
<transcript> {transcript} </transcript>
Task: Write one **concise and detailed** English caption that describes this single frame.
Rules:
- No hashtags, emojis, or quotation marks.
- Visuals are the source of truth. Use the transcript only if it clearly supports what is visible (e.g., names, places, spoken actions). Ignore unrelated audio.
- Be specific but cautious: no speculation or unseen details. If unsure, use generic terms (e.g., "a person," "a city street").
Output: Only the caption text.
"""


def save_base64_images(base64_images, output_dir='/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/VideoRAG/longervideos/base64_images', prefix="frame"):
    """
    Save base64 images to files.
    
    Args:
        base64_images: List of base64 encoded image strings
        output_dir: Directory path to save files
        prefix: Filename prefix (default: "frame")
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Option 1: Save as individual image files
    for i, base64_str in enumerate(base64_images):
        # Decode base64 back to image bytes
        img_bytes = base64.b64decode(base64_str)
        
        # Save as image file
        img_path = os.path.join(output_dir, f"{prefix}_{i:04d}.jpg")
        with open(img_path, 'wb') as f:
            f.write(img_bytes)
    
    print(f"Saved {len(base64_images)} images to {output_dir}")


def segment_caption(mode, video_name=None, video_path=None, segment_index2name=None, segment_times_info=None, caption_model=None, frames=None):
    if mode not in ('single', 'batch'):
        raise ValueError(f"mode must be 'single' or 'batch', got {mode!r}")
    
    with VideoFileClip(video_path) as video:
        for index in tqdm(segment_index2name, desc=f"Captioning Video {video_name} in {mode} mode"):
            try:
                frame_times = segment_times_info[index]["frame_times"]
                
                segment_transcript = segment_times_info[index]["transcript"]
                
                if mode == 'batch':
                    # Segment caption
                    video_frames = base64_encode_video(video, frame_times)
                    query = query_caption_prompt_form1.format(transcript=segment_transcript)
                    content = []
                    for frame in video_frames:
                        # Format the base64 image properly for the model
                        content.append({"type": "image", "image": f"data:image;base64,{frame}"})
                    content.append({"type": "text", "text": query})
                    
                    message = [{
                        "role": "user",
                        "content": content,
                    }]
                    
                    segment_caption_text = qwen2_5vl_request(mode, caption_model, message, max_retries=3, retry_delay=1.0)
                    segment_times_info[index]["caption"] = segment_caption_text
                    
                elif mode == 'single':
                    # Single frame captions   
                    video_frames = base64_encode_video(video, frame_times)  
                    query = query_caption_prompt_form1.format(transcript=segment_transcript)
                    message_list = []
                    for frame in video_frames:
                        message = [{
                            "role": "user",
                            "content": [
                                {"type": "image", "image": f"data:image;base64,{frame}"},
                                {"type": "text", "text": query},
                            ],
                        }]
                        message_list.append(message)
                    
                    single_frame_captions = qwen2_5vl_request(mode, caption_model, message_list, max_retries=3, retry_delay=1.0)
                    segment_times_info[index]["single_frame_captions"] = single_frame_captions
                    
            except Exception as e:
                print(f"[Error] Failed to process segment {index}: {e}")
                continue

        # Optional: Only call if running on GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return segment_times_info

def merge_segment_information(segment_index2name, segment_times_info):
    inserting_segments = {}
    for index in segment_index2name:
        inserting_segments[index] = {"content": None, "time": None}
        segment_name = segment_index2name[index]
        inserting_segments[index]["time"] = '-'.join(segment_name.split('-')[-2:])
        inserting_segments[index]["content"] = f"Caption:\n{segment_times_info[index]['caption']}\nTranscript:\n{segment_times_info[index]['transcript']}\n\n"
        inserting_segments[index]["transcript"] = segment_times_info[index]["transcript"]
        inserting_segments[index]["frame_times"] = segment_times_info[index]["frame_times"]
    return inserting_segments
        
def retrieved_segment_caption(caption_model, caption_tokenizer, query_keywords, retrieved_segments, video_path_db, video_segments, num_sampled_frames):    
    caption_result = {}
    relevant_keywords = set()

    for this_segment in tqdm(retrieved_segments, desc='Captioning Segments for Given Query'):
        video_name = '_'.join(this_segment.split('_')[:-1])
        index = this_segment.split('_')[-1]
        video_path = video_path_db._data[video_name]
        # timestamp = video_segments._data[video_name][index]["time"].split('-')
        frame_times = video_segments._data[video_name][index]["frame_times"]
        # start, end = eval(timestamp[0]), eval(timestamp[1])
        video = VideoFileClip(video_path)
        # frame_times = np.linspace(start, end, num_sampled_frames, endpoint=False)
        video_frames = base64_encode_video(video, frame_times)
        segment_transcript = video_segments._data[video_name][index]["transcript"]
        # query = f"The transcript of the current video:\n{segment_transcript}.\nGiven a question: {query}, you have to extract relevant information from the video and transcript for answering the question."
        query = query_caption_prompt_form1.format(segment_transcript=segment_transcript, keywords=query_keywords)

        # msgs = [{'role': 'user', 'content': video_frames + [query]}]
        params = {}
        params["use_image_id"] = False
        params["max_slice_nums"] = 2
        
        query1 = query_caption_prompt_form1.format(segment_transcript=segment_transcript, keywords=query_keywords)
        query2 = query_caption_prompt_form2.format(segment_transcript=segment_transcript, keywords=query_keywords)
        query3 = query_caption_prompt_form3.format(segment_transcript=segment_transcript, keywords=query_keywords)
        
        content1, content2, content3 = [], [], []
        for frame in video_frames:
            # Format the base64 image properly for the model
            content1.append({"type": "image", "image": f"data:image;base64,{frame}"})
            content2.append({"type": "image", "image": f"data:image;base64,{frame}"})
            content3.append({"type": "image", "image": f"data:image;base64,{frame}"})
        content1.append({"type": "text", "text": query1})
        content2.append({"type": "text", "text": query2})
        content3.append({"type": "text", "text": query3})
        
        message1 = [{
            "role": "user",
            "content": content1,
        }]
        message2 = [{
            "role": "user",
            "content": content2,
        }]
        message3 = [{
            "role": "user",
            "content": content3,
        }]
        
        segment_caption_text = qwen2_5vl_request('batch', (caption_model, caption_tokenizer), message1, json_parser=True, max_retries=3, retry_delay=1.0, message_backup1=message2, message_backup2=message3)
        # segment_caption = caption_model.chat(
        #     image=None,
        #     msgs=msgs,
        #     tokenizer=caption_tokenizer,
        #     **params
        # )
        # segment_caption = ollama_minicpm_complete(
        #             model="minicpm-o-8b",
        #             prompt=query,
        #             images=video_frames,
        #             options={
        #                 "use_image_id": False,
        #                 "max_slice_nums": 2,
        #             },
        #         )
        caption, keyword = process_segment_caption(segment_caption_text)
        caption_result[this_segment] = f"Caption:\n{caption}\n\n"
        relevant_keywords.update(keyword)
        torch.cuda.empty_cache()
    relevant_keywords = list(relevant_keywords)
    
    return caption_result, relevant_keywords