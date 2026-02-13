import asyncio
import html
import json
import logging
import os
import re
import numbers
from dataclasses import dataclass
from functools import wraps
from hashlib import md5
from typing import Any, Union
import cv2
import base64
import numpy as np
import tiktoken
from typing import Any, Union, List, Optional
from moviepy.video.io.VideoFileClip import VideoFileClip

logger = logging.getLogger("nano-graphrag")
ENCODER = None

tiktoken_cache_dir = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/tokenizer"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4")) 

def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    try:
        # If there is already an event loop, use it.
        loop = asyncio.get_event_loop()
    except RuntimeError:
        # If in a sub-thread, create a new event loop.
        logger.info("Creating a new event loop in a sub-thread.")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


def locate_json_string_body_from_string(content: str) -> Union[str, None]:
    """Locate the JSON string body from a string"""
    maybe_json_str = re.search(r"{.*}", content, re.DOTALL)
    if maybe_json_str is not None:
        return maybe_json_str.group(0)
    else:
        return None


def convert_response_to_json(response: str) -> dict:
    json_str = locate_json_string_body_from_string(response)
    assert json_str is not None, f"Unable to parse JSON from response: {response}"
    try:
        data = json.loads(json_str)
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON: {json_str}")
        raise e from None


def encode_string_by_tiktoken(content: str, model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.get_encoding("cl100k_base") # tiktoken.encoding_for_model(model_name)
    tokens = ENCODER.encode(content)
    return tokens


def decode_tokens_by_tiktoken(tokens: list[int], model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.get_encoding("cl100k_base")# tiktoken.encoding_for_model(model_name)
    content = ENCODER.decode(tokens)
    return content


def truncate_list_by_token_size(list_data: list, key: callable, max_token_size: int):
    """Truncate a list of data by token size"""
    if max_token_size <= 0:
        return []
    tokens = 0
    for i, data in enumerate(list_data):
        tokens += len(encode_string_by_tiktoken(key(data)))
        if tokens > max_token_size:
            return list_data[:i]
    return list_data


def compute_mdhash_id(content, prefix: str = ""):
    return prefix + md5(content.encode()).hexdigest()


def write_json(json_obj, file_name):
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2, ensure_ascii=False)


def load_json(file_name):
    if not os.path.exists(file_name):
        return None
    with open(file_name, encoding="utf-8") as f:
        return json.load(f)


# it's dirty to type, so it's a good way to have fun
def pack_user_ass_to_openai_messages(*args: str):
    roles = ["user", "assistant"]
    return [
        {"role": roles[i % 2], "content": content} for i, content in enumerate(args)
    ]


def is_float_regex(value):
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


def compute_args_hash(*args):
    return md5(str(args).encode()).hexdigest()


def split_string_by_multi_markers(content: str, markers: list[str]) -> list[str]:
    """Split a string by multiple markers"""
    if not markers:
        return [content]
    results = re.split("|".join(re.escape(marker) for marker in markers), content)
    return [r.strip() for r in results if r.strip()]


def enclose_string_with_quotes(content: Any) -> str:
    """Enclose a string with quotes"""
    if isinstance(content, numbers.Number):
        return str(content)
    content = str(content)
    content = content.strip().strip("'").strip('"')
    return f'"{content}"'


def list_of_list_to_csv(data: list[list]):
    return "\n".join(
        [
            ",\t".join([f"{enclose_string_with_quotes(data_dd)}" for data_dd in data_d])
            for data_d in data
        ]
    )


# -----------------------------------------------------------------------------------
# Refer the utils functions of the official GraphRAG implementation:
# https://github.com/microsoft/graphrag
def clean_str(input: Any) -> str:
    """Clean an input string by removing HTML escapes, control characters, and other unwanted characters."""
    # If we get non-string input, just give it back
    if not isinstance(input, str):
        return input

    result = html.unescape(input.strip())
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)


# Utils types -----------------------------------------------------------------------
@dataclass
class EmbeddingFunc:
    embedding_dim: int
    max_token_size: int
    model_name: str
    func: callable

    async def __call__(self, *args, **kwargs) -> np.ndarray:
        # Had to fix this as the embedding function took only one named argument put it's passed in
        # positionally, now we need to pass both
        kwargs['model_name'] = self.model_name
        
        # If there are positional arguments, convert them to keyword arguments
        if args:
            # Assuming the first positional argument is always 'texts'
            if len(args) == 1 and isinstance(args[0], list):
                kwargs['texts'] = args[0]
            else:
                raise ValueError("Unexpected positional arguments. Expected a single list of texts")
        # Call the function with the updated keyword arguments
        return await self.func(**kwargs)        


# Decorators ------------------------------------------------------------------------
def limit_async_func_call(max_size: int, waitting_time: float = 0.0001):
    """Add restriction of maximum async calling times for a async func"""

    def final_decro(func):
        """Not using async.Semaphore to aovid use nest-asyncio"""
        __current_size = 0

        @wraps(func)
        async def wait_func(*args, **kwargs):
            nonlocal __current_size
            while __current_size >= max_size:
                await asyncio.sleep(waitting_time)
            __current_size += 1
            result = await func(*args, **kwargs)
            __current_size -= 1
            return result

        return wait_func

    return final_decro


def wrap_embedding_func_with_attrs(**kwargs):
    """Wrap a function with attributes"""

    def final_decro(func) -> EmbeddingFunc:
        new_func = EmbeddingFunc(**kwargs, func=func)
        return new_func

    return final_decro

def remove_webm_with_mp4_equivalent(video_files):
    """
    Remove .webm files from video_files list if there's a corresponding .mp4 file
    with the same base filename.
    
    Args:
        video_files (list): List of video filenames
        
    Returns:
        list: Filtered list with .webm files removed where .mp4 equivalent exists
    """
    # Get all .mp4 base names (without extension)
    mp4_base_names = set()
    for file in video_files:
        if file.endswith('.mp4'):
            base_name = file[:-4]  # Remove .mp4 extension
            mp4_base_names.add(base_name)
    
    # Filter out .webm files that have corresponding .mp4 files
    filtered_files = []
    for file in video_files:
        if file.endswith('.webm'):
            base_name = file[:-5]  # Remove .webm extension
            if base_name not in mp4_base_names:
                filtered_files.append(file)
        else:
            filtered_files.append(file)
    
    return filtered_files

def base64_encode_video(
    video: Optional[VideoFileClip] = None,
    frame_times: Optional[List[float]] = None,
    imgs: Optional[np.ndarray] = None
):
    """
    Extract frames from video at specified times and convert to base64 strings.
    
    Args:
        video: MoviePy VideoFileClip object with get_frame method
        frame_times: List of time points to extract frames
        img: Single image array (RGB numpy array)
        
    Returns:
        List of base64 encoded image strings (without data:image/jpeg;base64, prefix)
    """
    base64_images = []
    
    # Process video frames
    if video is not None and frame_times is not None:
        for t in frame_times:
            try:
                # Get frame from MoviePy (returns RGB numpy array)
                frame = video.get_frame(t)
                # Ensure frame is uint8
                frame = frame.astype('uint8')
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                # Encode frame as JPEG (keeping original resolution)
                success, encoded_img = cv2.imencode('.jpg', frame_bgr)
                if success:
                    # Convert to base64 (without data URL prefix)
                    img_str = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
                    base64_images.append(img_str)
                else:
                    print(f"[Warning] Failed to encode frame at time {t}")
            except Exception as e:
                print(f"[Warning] Failed to process frame at time {t}: {e}")
                continue
    
    # Process single image
    if imgs is not None:
        try:
            base64_images = []
            for img in imgs:
                frame = img.astype('uint8')
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                success, encoded_img = cv2.imencode('.jpg', frame_bgr)
                if success:
                    # Convert to base64 (without data URL prefix)
                    img_str = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
                    base64_images.append(img_str)
                else:
                    print("[Warning] Failed to encode single image")
        except Exception as e:
            print(f"[Warning] Failed to process single image: {e}")
    
    return base64_images

def process_segment_caption(segment_caption_text):
    if isinstance(segment_caption_text, dict):
        # 如果是字典类型，提取 caption 和 relevant_keywords
        caption = segment_caption_text.get('caption', '')
        keyword = segment_caption_text.get('relevant_keywords', [])
    else:
        # 如果不是字典类型（默认为字符串），则直接赋值
        caption = segment_caption_text
        keyword = []
    
    return caption, keyword