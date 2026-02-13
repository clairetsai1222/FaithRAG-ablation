import asyncio
import os
import torch
from dataclasses import dataclass
import numpy as np
from nano_vectordb import NanoVectorDB
from tqdm import tqdm
from imagebind.models import imagebind_model

from .._utils import logger
from ..base import BaseVectorStorage
from .._videoutil import encode_video_segments, encode_string_query


@dataclass
class NanoVectorDBStorage(BaseVectorStorage):
    cosine_better_than_threshold: float = 0.2
    
    def __post_init__(self):
        self._client_file_name = os.path.join(
            self.global_config["working_dir"], f"vdb_{self.namespace}.json"
        )
        self._max_batch_size = self.global_config["llm"]["embedding_batch_num"]
        self._client = NanoVectorDB(
            self.embedding_func.embedding_dim, storage_file=self._client_file_name
        )
        self.cosine_better_than_threshold = self.global_config.get(
            "query_better_than_threshold", self.cosine_better_than_threshold
        )

    async def upsert(self, data: dict[str, dict]):
        logger.info(f"Inserting {len(data)} vectors to {self.namespace}")
        if not len(data):
            logger.warning("You insert an empty data to vector DB")
            return []
        list_data = [
            {
                "__id__": k,
                **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
            }
            for k, v in data.items()
        ]
        contents = [v["content"] for v in data.values()]
        batches = [
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]
        embeddings_list = await asyncio.gather(
            *[self.embedding_func(batch) for batch in batches]
        )
        embeddings = np.concatenate(embeddings_list)
        for i, d in enumerate(list_data):
            d["__vector__"] = embeddings[i]
        results = self._client.upsert(datas=list_data)
        return results

    async def query(self, query: str, top_k=5):
        embedding = await self.embedding_func([query])
        embedding = embedding[0]
        results = self._client.query(
            query=embedding,
            top_k=top_k,
            better_than_threshold=self.cosine_better_than_threshold,
        )
        results = [
            {**dp, "id": dp["__id__"], "distance": dp["__metrics__"]} for dp in results
        ]
        return results

    async def index_done_callback(self):
        self._client.save()


@dataclass
class NanoVectorDBVideoSegmentStorage(BaseVectorStorage):
    embedding_func = None
    segment_retrieval_top_k: float = 2
    
    def __post_init__(self):
        
        self._client_file_name = os.path.join(
            self.global_config["working_dir"], f"vdb_{self.namespace}.json"
        )
        self._max_batch_size = self.global_config["video_embedding_batch_num"]
        self._client = NanoVectorDB(
            self.global_config["video_embedding_dim"], storage_file=self._client_file_name
        )
        self.top_k = self.global_config.get(
            "segment_retrieval_top_k", self.segment_retrieval_top_k
        )
    
    async def upsert(self, video_name, segment_index2name, segment_times_info, video_output_format, frame_output_format):
        embedder = imagebind_model.imagebind_huge(pretrained=True).to('cuda:0')
        embedder.eval()
        
        logger.info(f"Inserting {len(segment_index2name)} segments to {self.namespace}")
        if not len(segment_index2name):
            logger.warning("You insert an empty data to vector DB")
            return []
        
        list_data, frame_paths = [], []
        # ===== MODIFIED: Added list to store frame times =====
        # frame_times_list = []  # NEW: Store frame times for each segment
        # ===== END MODIFICATION =====
        
        cache_path = os.path.join(self.global_config["working_dir"], '_cache', video_name)
        index_list = list(segment_index2name.keys())
        
        for index in index_list:
            list_data.append({
                "__id__": f"{video_name}_{index}",
                "__video_name__": video_name,
                "__index__": index,
            })
            segment_name = segment_index2name[index]
            seg_frame_time = segment_times_info[index]["frame_times"]
            seg_start_time = min(segment_times_info[index]["time_stamp"][0], 0)
            video_file = []
            for frame_time in seg_frame_time:
                formatted_time = "{:.2f}".format(frame_time)
                frame_file = f'{formatted_time}.{frame_output_format}'
                frame_path = os.path.join(cache_path, segment_name, frame_file)
                video_file.append(frame_path)
            frame_paths.append(video_file)
            # frame_times_list.append(sorted(seg_frame_time))

        # # ===== MODIFIED: Create batches with both video paths and frame times =====
        # batches = [
        #     frame_paths[i: i + self._max_batch_size]
        #     for i in range(0, len(frame_paths), self._max_batch_size)
        # ]
        # ===== END MODIFICATION =====
        
        embeddings = []
        # ===== MODIFIED: Updated loop to handle video paths and frame times =====
        for _batch_paths in tqdm(frame_paths, desc=f"Encoding Video Segments {video_name}"):
            # MODIFIED: Pass frame times to encoding function
            batch_embeddings = encode_video_segments(_batch_paths, embedder)
            embeddings.append(batch_embeddings)
        # ===== END MODIFICATION =====
        
        embeddings = torch.concat(embeddings, dim=0)
        embeddings = embeddings.numpy()
        
        for i, d in enumerate(list_data):
            d["__vector__"] = embeddings[i]
        
        results = self._client.upsert(datas=list_data)
        return results
    
    
    async def query(self, query: str):
        embedder = imagebind_model.imagebind_huge(pretrained=True).to("cuda:0")
        embedder.eval()
        
        embedding = encode_string_query(query, embedder)
        embedding = embedding[0]
        results = self._client.query(
            query=embedding,
            top_k=self.top_k,
            better_than_threshold=-1,
        )
        results = [
            {**dp, "id": dp["__id__"], "distance": dp["__metrics__"]} for dp in results
        ]
        return results
    
    async def index_done_callback(self):
        self._client.save()
