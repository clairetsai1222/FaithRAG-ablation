import os
import json
import logging
import warnings
import multiprocessing
import sys
import time
from datetime import datetime
import traceback

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

from hypervideorag._llm import *
from hypervideorag.hypervideorag import HyperVideoRAG, QueryParam
from hypervideorag._utils import remove_webm_with_mp4_equivalent

# List of collections to process
collections = [
    # "0-fights-in-animal-kingdom",
    "7-daubechies-art-and-mathematics-lecture",
    "9-dspy-lecture",
    "11-primetime-emmy-awards",
    # "12-journey-through-china",
    "14-education-united-nations",
    # "16-ahp-superdecision",
]

# Progress tracking
PROGRESS_FILE = "./longervideos/hypervideorag/hypervideorag-log/progress.json"
LOG_FILE = "./longervideos/hypervideorag/hypervideorag-log/processing.log"
ERROR_LOG_FILE = "./longervideos/hypervideorag/hypervideorag-log/error.log"
TIMING_LOG_FILE = "./longervideos/hypervideorag/hypervideorag-log/timing.log"

def setup_logging():
    """Set up logging to both file and console."""
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    
    # Main logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create formatters
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    error_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s')
    
    # File handler for general logs
    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Error file handler
    error_handler = logging.FileHandler(ERROR_LOG_FILE)
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(error_formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.addHandler(error_handler)
    
    return logger

def log_timing(collection_name, start_time, end_time, status="completed"):
    """Log timing information for collections."""
    elapsed_time = end_time - start_time
    timing_info = {
        "collection": collection_name,
        "start_time": datetime.fromtimestamp(start_time).isoformat(),
        "end_time": datetime.fromtimestamp(end_time).isoformat(),
        "elapsed_seconds": round(elapsed_time, 2),
        "elapsed_formatted": format_duration(elapsed_time),
        "status": status,
        "timestamp": datetime.now().isoformat()
    }
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(TIMING_LOG_FILE), exist_ok=True)
    
    # Append to timing log file
    with open(TIMING_LOG_FILE, 'a') as f:
        f.write(json.dumps(timing_info) + '\n')

def format_duration(seconds):
    """Format duration in human-readable format."""
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
    elif minutes > 0:
        return f"{int(minutes)}m {int(seconds)}s"
    else:
        return f"{int(seconds)}s"

def load_progress():
    """Load progress from file."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"Error loading progress file: {e}")
            return {"completed_collections": [], "current_collection": None, "completed_queries": {}}
    return {"completed_collections": [], "current_collection": None, "completed_queries": {}}

def save_progress(progress):
    """Save progress to file."""
    try:
        os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(progress, f, indent=2)
    except (IOError, OSError) as e:
        logging.error(f"Error saving progress file: {e}")

def get_completed_queries(sub_category):
    """Get list of completed query IDs for a collection."""
    answer_folder = f'./longervideos/hypervideorag/hypervideorag-answers/{sub_category}'
    if not os.path.exists(answer_folder):
        return []
    
    completed = []
    try:
        for filename in os.listdir(answer_folder):
            if filename.startswith('answer_') and filename.endswith('.md'):
                query_id = filename.replace('answer_', '').replace('.md', '')
                completed.append(query_id)
    except OSError as e:
        logging.error(f"Error reading completed queries for {sub_category}: {e}")
    
    return completed

def process_single_query(videorag, query_info, sub_category, max_retries=3):
    """Process a single query with retry logic."""
    query_id = query_info['id']
    query = query_info['question']
    answer_folder = f'./longervideos/hypervideorag/hypervideorag-answers/{sub_category}'
    answer_file = os.path.join(answer_folder, f'answer_{query_id}.md')
    
    # Skip if already completed
    if os.path.exists(answer_file):
        logging.info(f"Query {query_id} already completed, skipping")
        return True
    
    for attempt in range(max_retries):
        try:
            logging.info(f"Processing query {query_id} (attempt {attempt + 1}): {query[:100]}...")
            param = QueryParam(mode="hypervideorag")
            param.wo_reference = True
            
            response = videorag.query(query=query, param=param)

            
            # Ensure directory exists
            os.makedirs(answer_folder, exist_ok=True)
            
            # Save the response
            with open(answer_file, 'w', encoding='utf-8') as f:
                f.write(response)
            # Save the response
            
            logging.info(f"Successfully completed query {query_id}")
            return True
            
        except Exception as e:
            error_msg = f"Attempt {attempt + 1} failed for query {query_id}: {str(e)}"
            logging.error(error_msg)
            logging.error(f"Full traceback: {traceback.format_exc()}")
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                logging.info(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                logging.error(f"All attempts failed for query {query_id}")
                return False
            

def process_collection(sub_category, progress, logger):
    """Process a single collection: insert videos and query them."""
    collection_start_time = time.time()
    logger.info(f"Starting processing for collection: {sub_category}")
    
    try:
        # Set up paths and VideoRAG instance
        video_base_path = f'/inspire/hdd/global_user/zhujialing-p-zhujialing/exactness/{sub_category}/'
        
        # Check if video directory exists
        if not os.path.exists(video_base_path):
            error_msg = f"Video directory does not exist: {video_base_path}"
            logger.error(error_msg)
            log_timing(sub_category, collection_start_time, time.time(), "failed")
            return False
        
        video_files = sorted(os.listdir(video_base_path))
        video_files = remove_webm_with_mp4_equivalent(video_files)
        if not video_files:
            error_msg = f"No video files found in: {video_base_path}"
            logger.error(error_msg)
            log_timing(sub_category, collection_start_time, time.time(), "failed")
            return False
            
        video_paths = [os.path.join(video_base_path, f) for f in video_files]
        logger.info(f"Found {len(video_files)} video files for {sub_category}")
        
        # Check if insertion is needed
        workdir = f"./longervideos/hypervideorag/hypervideorag-workdir/{sub_category}"
        insertion_needed = not os.path.exists(os.path.join(workdir, "vectordb"))
        
        if insertion_needed:
            logger.info(f"Starting video insertion for {sub_category}")
            insertion_start_time = time.time()
            
            videorag = HyperVideoRAG(llm=longervideos_llm_config, working_dir=workdir)
            videorag.insert_video(video_path_list=video_paths)
            
            insertion_end_time = time.time()
            insertion_duration = format_duration(insertion_end_time - insertion_start_time)
            logger.info(f"Video insertion completed for {sub_category} in {insertion_duration}")
        else:
            logger.info(f"Video insertion already completed for {sub_category}, skipping")
        
        # Inference phase
        logger.info(f"Starting inference phase for {sub_category}")
        inference_start_time = time.time()
        
        videorag = HyperVideoRAG(llm=longervideos_llm_config, working_dir=workdir)
        
        answer_folder = f'./longervideos/hypervideorag/hypervideorag-answers/{sub_category}'
        os.makedirs(answer_folder, exist_ok=True)
        
        # Load queries
        dataset_path = f'/inspire/hdd/global_user/zhujialing-p-zhujialing/exactness/dataset.json'
        if not os.path.exists(dataset_path):
            error_msg = f"Dataset file does not exist: {dataset_path}"
            logger.error(error_msg)
            log_timing(sub_category, collection_start_time, time.time(), "failed")
            return False
            
        with open(dataset_path, 'r', encoding='utf-8') as f:
            longervideos = json.load(f)
        
        collection_id = sub_category.split('-')[0]
        if collection_id not in longervideos:
            error_msg = f"Collection ID {collection_id} not found in dataset"
            logger.error(error_msg)
            log_timing(sub_category, collection_start_time, time.time(), "failed")
            return False
            
        if not longervideos[collection_id] or 'questions' not in longervideos[collection_id][0]:
            error_msg = f"No questions found for collection {collection_id}"
            logger.error(error_msg)
            log_timing(sub_category, collection_start_time, time.time(), "failed")
            return False
            
        queries = longervideos[collection_id][0]['questions']
        logger.info(f"Found {len(queries)} queries for {sub_category}")
        
        # Get completed queries
        completed_queries = get_completed_queries(sub_category)
        logger.info(f"Found {len(completed_queries)} already completed queries for {sub_category}")
        
        # Process each query
        failed_queries = []
        processed_count = 0
        
        for i, query_info in enumerate(queries):
            query_id = query_info['id']
            
            # Skip if already completed
            if query_id in completed_queries:
                continue
            
            logger.info(f"Processing query {i+1}/{len(queries)} (ID: {query_id})")
                
            # Update current progress
            progress["current_collection"] = sub_category
            save_progress(progress)
            
            query_start_time = time.time()
            success = process_single_query(videorag, query_info, sub_category)
            query_end_time = time.time()
            
            if success:
                processed_count += 1
                logger.info(f"Query {query_id} completed in {format_duration(query_end_time - query_start_time)}")
            else:
                failed_queries.append(query_id)
        
        inference_end_time = time.time()
        inference_duration = format_duration(inference_end_time - inference_start_time)
        logger.info(f"Inference phase completed for {sub_category} in {inference_duration}")
        logger.info(f"Processed {processed_count} new queries, {len(failed_queries)} failed")
        
        if failed_queries:
            logger.warning(f"Failed to process {len(failed_queries)} queries for {sub_category}: {failed_queries}")
        else:
            logger.info(f"Successfully completed all queries for {sub_category}")
        
        # Mark collection as completed
        if sub_category not in progress["completed_collections"]:
            progress["completed_collections"].append(sub_category)
        progress["current_collection"] = None
        save_progress(progress)
        
        collection_end_time = time.time()
        total_duration = format_duration(collection_end_time - collection_start_time)
        logger.info(f"Completed processing for collection: {sub_category} in {total_duration}")
        
        # Log timing information
        log_timing(sub_category, collection_start_time, collection_end_time, 
                  "completed" if not failed_queries else "completed_with_errors")
        
        return True
        
    except Exception as e:
        collection_end_time = time.time()
        error_msg = f"Failed to process collection {sub_category}: {str(e)}"
        logger.error(error_msg)
        logger.error(f"Full traceback: {traceback.format_exc()}")
        
        # Log timing for failed collection
        log_timing(sub_category, collection_start_time, collection_end_time, "failed")
        
        return False

def print_timing_summary():
    """Print a summary of timing information."""
    if not os.path.exists(TIMING_LOG_FILE):
        return
    
    try:
        timing_data = []
        with open(TIMING_LOG_FILE, 'r') as f:
            for line in f:
                if line.strip():
                    timing_data.append(json.loads(line.strip()))
        
        if not timing_data:
            return
        
        print("\n" + "="*80)
        print("TIMING SUMMARY")
        print("="*80)
        
        total_time = 0
        for entry in timing_data:
            collection = entry['collection']
            duration = entry['elapsed_formatted']
            status = entry['status']
            print(f"{collection:<40} {duration:>15} [{status}]")
            total_time += entry['elapsed_seconds']
        
        print("-"*80)
        print(f"{'TOTAL TIME':<40} {format_duration(total_time):>15}")
        print("="*80)
        
    except Exception as e:
        logging.error(f"Error printing timing summary: {e}")

def main():
    """Main function with resume capability."""
    main_start_time = time.time()
    logger = setup_logging()
    progress = load_progress()
    
    logger.info("=== RAG Processing Started ===")
    logger.info(f"Total collections to process: {len(collections)}")
    
    # Filter collections based on progress
    remaining_collections = [c for c in collections if c not in progress["completed_collections"]]
    
    if progress["completed_collections"]:
        logger.info(f"Resuming from previous run. Completed collections: {progress['completed_collections']}")
    
    if progress["current_collection"] and progress["current_collection"] in remaining_collections:
        # Resume from current collection
        logger.info(f"Resuming collection: {progress['current_collection']}")
        collections_to_process = [progress["current_collection"]] + [c for c in remaining_collections if c != progress["current_collection"]]
    else:
        collections_to_process = remaining_collections
    
    logger.info(f"Collections to process: {collections_to_process}")
    
    if not collections_to_process:
        logger.info("All collections have been completed!")
        print_timing_summary()
        return
    
    # Process each collection
    successful_collections = 0
    failed_collections = 0
    
    for i, sub_category in enumerate(collections_to_process):
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing collection {i + 1}/{len(collections_to_process)}: {sub_category}")
        logger.info(f"Overall progress: {len(progress['completed_collections']) + i}/{len(collections)}")
        logger.info(f"{'='*50}")
        
        success = process_collection(sub_category, progress, logger)
        
        if success:
            successful_collections += 1
            logger.info(f"✓ Collection {sub_category} completed successfully")
        else:
            failed_collections += 1
            logger.error(f"✗ Collection {sub_category} failed")
            logger.error(f"You can restart the script to resume from here.")
            break
    
    main_end_time = time.time()
    total_duration = format_duration(main_end_time - main_start_time)
    
    logger.info(f"\n{'='*50}")
    logger.info("=== RAG Processing Summary ===")
    logger.info(f"Total runtime: {total_duration}")
    logger.info(f"Successful collections: {successful_collections}")
    logger.info(f"Failed collections: {failed_collections}")
    logger.info(f"Total completed collections: {len(progress['completed_collections'])}")
    logger.info("=== RAG Processing Completed ===")
    
    # Print timing summary
    print_timing_summary()

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    main()