import sys
import os
import re
import json
import pdb
import torch 
import gc
import openai
import asyncio
import logging
import tiktoken
from datetime import datetime
from transformers import AutoTokenizer
from typing import Union
from collections import Counter, defaultdict
import warnings
from ._splitter import SeparatorSplitter


from ._utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    decode_tokens_by_tiktoken,
    encode_string_by_tiktoken,
    is_float_regex,
    list_of_list_to_csv,
    pack_user_ass_to_openai_messages,
    split_string_by_multi_markers,
    truncate_list_by_token_size,
    process_combine_contexts, # hyperrag
    exec_merge_lists,
    rerank_merge_columns,
    add_rerank_column,
    column_extract_and_calculate_max,
    reorder_table_by_column,
    check_token_length
)
from .base import (
    BaseKVStorage,
    BaseVectorStorage,
    SingleCommunitySchema, # 社区模式识别好像没有用到
    CommunitySchema,
    TextChunkSchema,
    QueryParam,
    BaseHypergraphStorage, # hyperrag
)
from .prompt import GRAPH_FIELD_SEP, PROMPTS
from ._videoutil import (
    retrieved_segment_caption,
)

from ._llm import (
    QwenRerankerClient,
    CaptionModelManager
)

tiktoken_cache_dir = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/tokenizer"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# videorag = hyperrag作用一致
def chunking_by_token_size(
    content: str, # hyperrag用途未知
    tokens_list: list[list[int]], # videorag
    doc_keys, # videorag
    tiktoken_model,
    overlap_token_size=128,
    max_token_size=1024,
):
    
    tokens = encode_string_by_tiktoken(content, model_name=tiktoken_model)
    results = []
    for index, tokens in enumerate(tokens_list):
        chunk_token = []
        lengths = []
        for start in range(0, len(tokens), max_token_size - overlap_token_size):

            chunk_token.append(tokens[start : start + max_token_size])
            lengths.append(min(max_token_size, len(tokens) - start))

        # here somehow tricky, since the whole chunk tokens is list[list[list[int]]] for corpus(doc(chunk)),so it can't be decode entirely
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        for i, chunk in enumerate(chunk_token):

            results.append(
                {
                    "tokens": lengths[i],
                    "content": chunk.strip(),
                    "chunk_order_index": i,
                    "full_doc_id": doc_keys[index],
                }
            )
    return results

# videorag for video segments
def chunking_by_video_segments(
    tokens_list: list[list[int]],
    doc_keys,
    tiktoken_model,
    max_token_size=1024,
):
    # make sure each segment is not larger than max_token_size
    for index in range(len(tokens_list)):
        if len(tokens_list[index]) > max_token_size:
            tokens_list[index] = tokens_list[index][:max_token_size]
    
    results = []
    chunk_token = []
    chunk_segment_ids = []
    chunk_order_index = 0
    for index, tokens in enumerate(tokens_list):
        
        if len(chunk_token) + len(tokens) <= max_token_size:
            # add new segment
            chunk_token += tokens.copy()
            chunk_segment_ids.append(doc_keys[index])
        else:
            # save the current chunk
            chunk = tiktoken_model.decode(chunk_token)
            results.append(
                {
                    "tokens": len(chunk_token),
                    "content": chunk.strip(),
                    "chunk_order_index": chunk_order_index,
                    "video_segment_id": chunk_segment_ids,
                }
            )
            # new chunk with current segment as begin
            chunk_token = []
            chunk_segment_ids = []
            chunk_token += tokens.copy()
            chunk_segment_ids.append(doc_keys[index])
            chunk_order_index += 1
    
    # save the last chunk
    if len(chunk_token) > 0:
        chunk = tiktoken_model.decode(chunk_token)
        results.append(
            {
                "tokens": len(chunk_token),
                "content": chunk.strip(),
                "chunk_order_index": chunk_order_index,
                "video_segment_id": chunk_segment_ids,
            }
        )
    
    return results

# 通过分隔符进行分割  
def chunking_by_seperators(
    tokens_list: list[list[int]],
    doc_keys,
    tiktoken_model,
    overlap_token_size=128,
    max_token_size=1024,
):

    splitter = SeparatorSplitter(
        separators=[
            tiktoken_model.encode(s) for s in PROMPTS["default_text_separator"]
        ],
        chunk_size=max_token_size,
        chunk_overlap=overlap_token_size,
    )
    results = []
    for index, tokens in enumerate(tokens_list):
        chunk_token = splitter.split_tokens(tokens)
        lengths = [len(c) for c in chunk_token]

        # here somehow tricky, since the whole chunk tokens is list[list[list[int]]] for corpus(doc(chunk)),so it can't be decode entirely
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        for i, chunk in enumerate(chunk_token):

            results.append(
                {
                    "tokens": lengths[i],
                    "content": chunk.strip(),
                    "chunk_order_index": i,
                    "full_doc_id": doc_keys[index],
                }
            )

    return results

def get_chunks(new_videos, chunk_func=chunking_by_video_segments, **chunk_func_params):
    inserting_chunks = {}

    new_videos_list = list(new_videos.keys())
    for video_name in new_videos_list:
        segment_id_list = list(new_videos[video_name].keys())
        docs = [new_videos[video_name][index]["content"] for index in segment_id_list]
        doc_keys = [f'{video_name}_{index}' for index in segment_id_list]

        ENCODER = tiktoken.get_encoding("cl100k_base") # ENCODER = tiktoken.encoding_for_model("gpt-4o")
        tokens = ENCODER.encode_batch(docs, num_threads=16)
        chunks = chunk_func(
            tokens, doc_keys=doc_keys, tiktoken_model=ENCODER, **chunk_func_params
        )

        for chunk in chunks:
            inserting_chunks.update(
                {compute_mdhash_id(chunk["content"], prefix="chunk-"): chunk}
            )

    return inserting_chunks

# summarize the descriptions of the entity
# ==_handle_entity_relation_summary
async def _handle_entity_summary(
    entity_or_relation_name: str,
    description: str,
    global_config: dict,
) -> str:
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    llm_max_tokens = global_config["llm"]["cheap_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_summary_to_max_tokens"]

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_entity_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_or_relation_name,
        description_list=use_description.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_or_relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        logger.error(f"entity description summary not found.")
        summary = use_description
    return summary

# summarize the additional properties of the entity
# hyperag only
async def _handle_entity_additional_properties(
    entity_name: str,
    additional_properties: str,
    global_config: dict,
) -> str:
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    llm_max_tokens = global_config["llm"]["cheap_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_additional_properties_to_max_tokens"] # 可能需要修改 entity_properties_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(additional_properties, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return additional_properties
    prompt_template = PROMPTS["summarize_entity_additional_properties"]
    use_additional_properties = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_name,
        additional_properties_list=use_additional_properties.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        print("entity additional_properties summary not found")
        summary = use_additional_properties
    return summary

# summarize the descriptions of the relation
# hyperag only
async def _handle_relation_summary(
    relation_name: str,
    description: str,
    global_config: dict,
) -> str:
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    llm_max_tokens = global_config["llm"]["cheap_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["relation_summary_to_max_tokens"]  # 可能需要修改  relation_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_relation_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        relation_name=relation_name,
        relation_description_list=use_description.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        print("relation description summary not found")
        summary = use_description
    return summary

# hyperrag summarize the keywords of the relation
# hyperag only
async def _handle_relation_keywords_summary(
    relation_name: str,
    keywords: str,
    global_config: dict,
) -> str:
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    llm_max_tokens = global_config["llm"]["cheap_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["relation_keywords_to_max_tokens"]  # 可能需要修改relation_keywords_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(keywords, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return keywords
    prompt_template = PROMPTS["summarize_relation_keywords"]
    use_keywords = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        relation_name=relation_name,
        keywords_list=use_keywords.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        print("relation keywords summary not found")
        summary = use_keywords
    return summary


async def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or record_attributes[0].lower() != '"entity"':
        return None
    # pdb.set_trace()
    # add this record as a node in the G
    entity_name = clean_str(record_attributes[1].upper())
    entity_type = clean_str(record_attributes[2].upper())
    entity_description = clean_str(record_attributes[3])
    entity_source_id = chunk_key
    entity_additional_properties = clean_str(record_attributes[4:])
    if entity_name.strip():
        return dict(
            entity_name=entity_name,
            entity_type=entity_type,
            description=entity_description,
            source_id=entity_source_id,
            additional_properties=entity_additional_properties,
        )
    else:
        return None


async def _handle_single_relationship_extraction_low(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 6 or record_attributes[0] != '"Low-order Hyperedge"':
        return None
    # add this record as hyperedge
    entity_num = len(record_attributes) - 3
    entities = []
    for i in range(1, entity_num):
        entities.append(clean_str(record_attributes[i].upper()))
    edge_description = clean_str(record_attributes[-3])

    edge_keywords = clean_str(record_attributes[-2])
    edge_source_id = chunk_key
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 0.75 # 如果无权重，则默认0.75
    )
    return dict(
        entityN=entities,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,
        source_id=edge_source_id,
        level_hg="Low-order Hyperedge",
    )

async def _handle_single_relationship_extraction_high(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 7 or record_attributes[0] != '"High-order Hyperedge"':
        return None
    # add this record as hyperedge
    entity_num = len(record_attributes) - 4
    entities = []
    for i in range(1, entity_num):
        entities.append(clean_str(record_attributes[i].upper()))
    edge_description = clean_str(record_attributes[-4])
    edge_keywords = clean_str(record_attributes[-2])
    edge_source_id = chunk_key
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 0.75
    )
    return dict(
        entityN=entities,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,
        source_id=edge_source_id,
        level_hg="High-order Hyperedge",
    )


async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_hypergraph_inst,
    global_config: dict,
):
    already_entity_types = []
    already_source_ids = []
    already_description = []
    already_additional_properties = []

    already_node = await knowledge_hypergraph_inst.get_vertex(entity_name)
    # pdb.set_trace()
    if already_node is not None:
        if already_node["entity_type"] is None:
            print(f"The entity_type of {already_node['entity_name']} is None")
        if already_node["description"] is None:
            print(f"The description of {already_node['entity_name']} is None")
        if already_node["additional_properties"] is None:
            print(f"The additional_properties of {already_node['entity_name']} is None")

        already_entity_types.append(already_node["entity_type"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_node["description"])
        already_additional_properties.append(already_node["additional_properties"])
    # pdb.set_trace()
    entity_type = sorted(
        Counter(
            [dp["entity_type"] for dp in nodes_data] + already_entity_types
        ).items(),
        key=lambda x: x[1],
        reverse=True,
    )[0][0]

    for node in nodes_data:
        if node["entity_type"] is None:
            print(f"The entity_type of {entity_name} is None")
        if node["description"] is None:
            print(f"The description of {entity_name} is None")
        if node["additional_properties"] is None:
            print(f"The additional properties of {entity_name} is None")
    # nodes_data = [dp["description"] for dp in nodes_data if dp["description"] is not None]

    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in nodes_data] + already_description))
    )
    additional_properties = GRAPH_FIELD_SEP.join(
        sorted(set(
            prop
            for dp in nodes_data
            for prop in dp["additional_properties"]
        ) | set(already_additional_properties))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    description = await _handle_entity_summary(
        entity_name, description, global_config
    )
    additional_properties = await _handle_entity_additional_properties( 
        entity_name, additional_properties, global_config
    )
    node_data = dict(
        entity_type=entity_type,
        description=description,
        source_id=source_id,
        additional_properties=additional_properties,
    )
    await knowledge_hypergraph_inst.upsert_vertex(
        entity_name,
        node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data

# add order
async def _merge_edges_then_upsert(
    src_id: str,
    tgt_id: str,
    edges_data: list[dict],
    knowledge_hypergraph_inst:BaseHypergraphStorage,
    global_config: dict,
):
    already_weights = []
    already_source_ids = []
    already_description = []
    already_keywords = []
    already_order = [] # videorag

    id_set = tuple([src_id, tgt_id])

    if await knowledge_hypergraph_inst.has_hyperedge(id_set):
        already_edge = await knowledge_hypergraph_inst.get_hyperedge(id_set)
        already_weights.append(already_edge["weight"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_edge["description"])
        already_keywords.extend(
            split_string_by_multi_markers(already_edge["keywords"], [GRAPH_FIELD_SEP])
        )
        already_order.append(already_edge.get("order", 1))

    # [numberchiffre]: `Relationship.order` is only returned from DSPy's predictions
    order = min([dp.get("order", 1) for dp in edges_data] + already_order)
    weight = sum([dp["weight"] for dp in edges_data] + already_weights)
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in edges_data] + already_description))
    )
    keywords = GRAPH_FIELD_SEP.join(
        sorted(set([dp["keywords"] for dp in edges_data] + already_keywords))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in edges_data] + already_source_ids)
    )

    for need_insert_id in id_set:
        if not (await knowledge_hypergraph_inst.has_vertex(need_insert_id)):
            await knowledge_hypergraph_inst.upsert_vertex(
                need_insert_id,
                v_data={
                    "source_id": source_id,
                    "description": description, # "UNKNOWN", # 超边描述
                    "additional_properties": "UNKNOWN", # 超边关键词
                    "entity_type": "UNKNOWN",
                },
            )
    description = await _handle_relation_summary(  # 应该重新写一个针对超边描述进行合并的函数
        id_set, description, global_config
    )

    filter_keywords = await _handle_relation_keywords_summary(  # 应该重新写一个针对超边的关键词进行合并的函数
        id_set, keywords, global_config
    )

    await knowledge_hypergraph_inst.upsert_hyperedge(
        id_set,
        dict(
            description=description,
            keywords=filter_keywords,
            source_id=source_id,
            weight=weight
        ),
    )

    edge_data = dict(
        id_set=id_set,
        description=description,
        keywords=filter_keywords,
        weight=weight
    )

    return edge_data

async def extract_entities(
    chunks: dict[str, TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict,
) -> BaseHypergraphStorage | None:
    use_llm_func: callable = global_config["llm"]["best_model_func"]
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]

    ordered_chunks = list(chunks.items())

    entity_extract_prompt = PROMPTS["entity_extraction"]
    # We can choose the example what we want from the prompt.
    example_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"]
    )
    example_prompt = PROMPTS["entity_extraction_examples"][3]
    example_str = example_prompt.format(**example_base)

    context_base = dict(
        language=PROMPTS["DEFAULT_LANGUAGE"],
        entity_types=",".join(PROMPTS["DEFAULT_ENTITY_TYPES"]),
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        examples = example_str
    )
    continue_prompt = PROMPTS["entity_continue_extraction"]
    if_loop_prompt = PROMPTS["entity_if_loop_extraction"]

    already_processed = 0
    already_entities = 0
    already_relations = 0
    already_relations_low = 0
    already_relations_high = 0

    async def _process_single_content(chunk_key_dp: tuple[str, TextChunkSchema]):
        nonlocal already_processed, already_entities, already_relations, already_relations_low, already_relations_high
        chunk_key = chunk_key_dp[0]
        chunk_dp = chunk_key_dp[1]
        content = chunk_dp["content"]
        hint_prompt = entity_extract_prompt.format(**context_base, query=content)
        final_result = await use_llm_func(prompt=hint_prompt)
        
        if final_result is None:
            return None,None,None,None

        history = pack_user_ass_to_openai_messages(hint_prompt, final_result)
        for now_glean_index in range(entity_extract_max_gleaning):
            glean_result = await use_llm_func(continue_prompt, history_messages=history)
            if glean_result is None:
                break

            history += pack_user_ass_to_openai_messages(continue_prompt, glean_result)
            final_result += glean_result 
            if now_glean_index == entity_extract_max_gleaning - 1:
                break

            if_loop_result: str = await use_llm_func(
                if_loop_prompt, history_messages=history
            )
            if_loop_result = if_loop_result.strip().strip('"').strip("'").lower()
            if if_loop_result != "yes":
                break

        records = split_string_by_multi_markers(
            final_result,
            [context_base["record_delimiter"], context_base["completion_delimiter"]],
        )

        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        maybe_edges_low = defaultdict(list)
        maybe_edges_high = defaultdict(list)
        for record in records:
            record = re.search(r"\((.*)\)", record)
            if record is None:
                continue
            record = record.group(1)
            record_attributes = split_string_by_multi_markers(
                record, [context_base["tuple_delimiter"]]
            )
            if_entities = await _handle_single_entity_extraction(
                record_attributes, chunk_key
            )
            # pdb.set_trace()
            if if_entities is not None:
                maybe_nodes[if_entities["entity_name"]].append(if_entities)
                continue

            if_relation = await _handle_single_relationship_extraction_low(
                record_attributes, chunk_key
            )
            if if_relation is not None:
                maybe_edges[tuple((if_relation["entityN"]))].append(
                    if_relation
                )
                maybe_edges_low[tuple((if_relation["entityN"]))].append(
                    if_relation
                )

            if_relation = await _handle_single_relationship_extraction_high(
                record_attributes, chunk_key
            )
            if if_relation is not None:
                maybe_edges[tuple((if_relation["entityN"]))].append(
                    if_relation
                )
                maybe_edges_high[tuple((if_relation["entityN"]))].append(
                    if_relation
                )

        already_processed += 1
        already_entities += len(maybe_nodes)
        already_relations += len(maybe_edges)
        already_relations_low += len(maybe_edges_low)
        already_relations_high += len(maybe_edges_high)
        now_ticks = PROMPTS["process_tickers"][
            already_processed % len(PROMPTS["process_tickers"])
        ]

        # 计算用时
        current_time = datetime.now()
        time = current_time - begin_time
        total_seconds = int(time.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        # 进度条
        percent = (already_processed / len(ordered_chunks)) * 100
        bar_length = int(50 * already_processed // len(ordered_chunks))
        bar = '█' * bar_length + '-' * (50 - bar_length)
        sys.stdout.write(
            f'\n\r|{bar}| {percent:.2f}% |{hours:02}:{minutes:02}:{seconds:02}| {now_ticks} Processed, {already_entities} entities, {already_relations} relations, {already_relations_low} relations_low, {already_relations_high} relations_high \n')
        sys.stdout.flush()
        return dict(maybe_nodes), dict(maybe_edges), dict(maybe_edges_low), dict(maybe_edges_high)

    # ----------------------------------------------------------------------------
    # use_llm_func is wrapped in ascynio.Semaphore, limiting max_async callings
    begin_time = datetime.now()
    logger.info("Extracting Entity form content......")
    results = await asyncio.gather(
        *[_process_single_content(c) for c in ordered_chunks ]
    )
    logger.info("entity extraction finished")
    
    # print()  # clear the progress bar
    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)
    high = defaultdict(list)
    low = defaultdict(list)
    for m_nodes, m_edges, low_edge, high_edge in results:
        if m_nodes is not None:
            for k, v in m_nodes.items():
                maybe_nodes[k].extend(v)
        if m_edges is not None:
            for k, v in m_edges.items():
                maybe_edges[tuple(sorted(k))].extend(v)
        if low_edge is not None:
            for k, v in low_edge.items():
                low[tuple(sorted(k))].extend(v)
        if high_edge is not None:
            for k, v in high_edge.items():
                high[tuple(sorted(k))].extend(v)
        if m_nodes is None or m_edges is None or low_edge is None or high_edge is None:
            print("extract a element that is None")
    # --------------------update the hypergraph database------------------------------
    all_entities_data = await asyncio.gather(
        *[
            _merge_nodes_then_upsert(k, v, knowledge_hypergraph_inst, global_config)
            for k, v in maybe_nodes.items()
        ]
    )

    all_relationships_data = await asyncio.gather(
        *[
            _merge_edges_then_upsert(k[0], k[1], v, knowledge_hypergraph_inst, global_config)
            for k, v in maybe_edges.items()
        ]
    )
    if not len(all_entities_data):
        logger.warning("Didn't extract any entities, maybe your LLM is not working")
        return None
    if not len(all_relationships_data):
        logger.warning(
            "Didn't extract any relationships, maybe your LLM is not working"
        )
        return None

    if entity_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                "content": dp["entity_name"] + dp["description"],
                "entity_name": dp["entity_name"],
            }
            for dp in all_entities_data
        }
        await entity_vdb.upsert(data_for_vdb)

    if relationships_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(str(sorted(dp["id_set"])), prefix="rel-"): {
                "id_set": dp["id_set"],
                "content": dp["keywords"]
                           + str(dp["id_set"])
                           + dp["description"],
            }
            for dp in all_relationships_data
        }
        await relationships_vdb.upsert(data_for_vdb)

    return knowledge_hypergraph_inst

# HyperRAGOnly
async def _build_entity_query_context(
    query,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k)
    if not len(results):
        return None, None, None
    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(r["entity_name"]) for r in results]
    )

    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(r["entity_name"]) for r in results]
    )

    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_hypergraph_inst
    )

    use_relations = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_hypergraph_inst
    )

    logger.info(
        f"entity query uses {len(node_datas)} entites, {len(use_relations)} relations, {len(use_text_units)} text units"
    )
    entities_section_list = [["id", "entity", "type", "description", "additional properties", "rank"]]
    for i, n in enumerate(node_datas):
        entities_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n.get("additional_properties", "UNKNOWN"),
                n["rank"],
            ]
        )

    entities_context = list_of_list_to_csv(entities_section_list)

    relations_section_list = [
        ["id", "entity set", "description", "keywords", "weight", "rank"]
    ]
    for i, e in enumerate(use_relations):
        relations_section_list.append(
            [
                i,
                e["src_tgt"],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
            ]
        )

    relations_context = list_of_list_to_csv(relations_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    combination = f"""
    -----Entities-----
    ```csv
    {entities_context}
    ```
    -----Relationships-----
    ```csv
    {relations_context}
    ```
    -----Sources-----
    ```csv
    {text_units_context}
    ```
    """
    return combination, entities_section_list, relations_section_list

## Hyper+Video combined == _find_most_related_segments_from_entities
async def _find_most_related_entity_segmentIDs(
    reranker_client, 
    query: str,
    topk_chunks: int,
    combined_entities: list[list], 
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_graph_inst: BaseHypergraphStorage,
    rank_attenuation: int = 0.7
):  
    """
    基于retrieved的相关entity进行排名，并返回topk_chunks个最相关的segment video ID set
    combined_entities => [["id", "entity", "type", "description", "additional properties", "rank"]]
    """
    # 1. 用qwen3 reranker得到rerank score
    # ------------将combined_entities中的每个sub list 变成 str，并剔除标题行-------------
    merge_columns =  ["entity", "type", "description", "additional properties"]
    rerank_doc = rerank_merge_columns(combined_entities, merge_columns)
    rerank_scores = reranker_client.rerank(query, rerank_doc)
    reranked_entities = add_rerank_column(combined_entities, rerank_scores, "rerank")
    # 2. 统计max rank
    rank, max_rank = column_extract_and_calculate_max(reranked_entities, "rank")
    # 3. 计算最终排名final_score = rerank * (rank/max_rank)^a
    if len(rerank_scores) != len(rank):
        raise ValueError("rerank and rank lists must have the same length.")
    final_scores = []
    for rrk, rk in zip(rerank_scores, rank):
        score = rrk * (rk / max_rank) ** rank_attenuation
        final_scores.append(score)
    final_entities = add_rerank_column(reranked_entities, final_scores, "final_score")
    # 4. 依照final_scores排名重新排序，并更新id
    chosed_entities = reorder_table_by_column(final_entities, "final_score", topk_chunks)
    print("chosed_entities:\n", chosed_entities)
    # 5. 从entity name得到source_id,最后再从source_id关联到video segment ID
    entity_names , _ = column_extract_and_calculate_max(chosed_entities, "entity")
    entity_meta_datas = await asyncio.gather(
            *[knowledge_graph_inst.get_vertex(entity_name) for entity_name in entity_names]
        )
    # 5.1 获取所有 chunk_ids  
    all_chunk_ids = []  
    for chunk in entity_meta_datas:  
        chunk_ids = split_string_by_multi_markers(chunk['source_id'], [GRAPH_FIELD_SEP])  
        all_chunk_ids.extend(chunk_ids)  
    # 5.2 获取文本块数据  
    chunk_datas = await text_chunks_db.get_by_ids(all_chunk_ids)  
    # 5.3 提取视频片段ID  
    chunk_related_segments = set()  
    for chunk_data in chunk_datas:  
        if chunk_data is not None:  
            for s_id in chunk_data['video_segment_id']:  
                chunk_related_segments.add(s_id)
    return chunk_related_segments


async def _find_most_related_relation_segmentIDs(
    reranker_client, 
    query: str,
    topk_chunks: int,
    combined_relationships: list[list], 
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_graph_inst: BaseHypergraphStorage,
    rank_attenuation: int = 0.7,
    weight_attenuation: int = 0.7
):  
    """
    基于retrieved的相关relation进行排名，并返回topk_chunks个最相关的segment video ID set
    combined_relationships ==>  ["id", "entity set", "description", "keywords", "weight", "rank"]
    """
    # 1. 用qwen3 reranker得到rerank score
    # ------------将combined_entities中的每个sub list 变成 str，并剔除标题行-------------
    merge_columns =  ["entity set", "description", "keywords"]
    rerank_doc = rerank_merge_columns(combined_relationships, merge_columns)
    rerank_scores = reranker_client.rerank(query, rerank_doc)
    reranked_relations = add_rerank_column(combined_relationships, rerank_scores, "rerank")
    # 2. 统计max rank
    weight, max_weight = column_extract_and_calculate_max(reranked_relations, "weight")
    rank, max_rank = column_extract_and_calculate_max(reranked_relations, "rank")
    # 3. 计算最终排名final_score = rerank * (rank/max_rank)^a * (weight/max_weight)^b
    if len(rerank_scores) != len(rank) or len(weight) != len(rank) or len(rerank_scores) != len(weight):
        raise ValueError("rerank, weight and rank lists must have the same length.")
    final_scores = []
    for rrk, w, rk in zip(rerank_scores, weight, rank):
        score = rrk * ((rk / max_rank) ** rank_attenuation) * ((w / max_weight) ** weight_attenuation)
        final_scores.append(score)
    final_relations = add_rerank_column(reranked_relations, final_scores, "final_score")
    # 4. 依照final_scores排名重新排序，并更新id
    chosed_relations = reorder_table_by_column(final_relations, "final_score", topk_chunks)
    print("chosed_relations:\n", chosed_relations)
    # 5. 从entity name得到source_id,最后再从source_id关联到video segment ID
    relations , _ = column_extract_and_calculate_max(chosed_relations, "entity set")
    relation_meta_datas = await asyncio.gather(
            *[knowledge_graph_inst.get_hyperedge(relation) for relation in relations]
        )
    # 5.1 获取所有 chunk_ids  
    all_chunk_ids = []  
    for chunk in relation_meta_datas:  
        chunk_ids = split_string_by_multi_markers(chunk['source_id'], [GRAPH_FIELD_SEP])  
        all_chunk_ids.extend(chunk_ids)  
    # 5.2 获取文本块数据  
    chunk_datas = await text_chunks_db.get_by_ids(all_chunk_ids)  
    # 5.3 提取视频片段ID  
    chunk_related_segments = set()  
    for chunk_data in chunk_datas:  
        if chunk_data is not None:  
            for s_id in chunk_data['video_segment_id']:  
                chunk_related_segments.add(s_id)
    return chunk_related_segments


# HyperRAGonly
async def _find_most_related_text_unit_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in node_datas
    ]

    edges = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_nbr_e_of_vertex(dp['entity_name']) for dp in node_datas]
    )

    all_one_hop_nodes = set()
    for this_edges in edges:
        if not this_edges:
            continue
        all_one_hop_nodes.update([e for e in this_edges])

    all_one_hop_nodes = list(all_one_hop_nodes)
    all_one_hop_nodes_data = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(e) for e in all_one_hop_nodes]
    )
    
    # Add null check for node data
    all_one_hop_text_units_lookup = {
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
        if v is not None and "source_id" in v  # Add source_id check
    }

    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
        for c_id in this_text_units:
            if c_id in all_text_units_lookup:
                continue
            relation_counts = 0
            if this_edges:  # Add check for None edges
                for e in this_edges:
                    if (
                        e in all_one_hop_text_units_lookup
                        and c_id in all_one_hop_text_units_lookup[e]
                    ):
                        relation_counts += 1
            
            chunk_data = await text_chunks_db.get_by_id(c_id)
            if chunk_data is not None and "content" in chunk_data:  # Add content check
                all_text_units_lookup[c_id] = {
                    "data": chunk_data,
                    "order": index,
                    "relation_counts": relation_counts,
                }

    # Filter out None values and ensure data has content
    all_text_units = [
        {"id": k, **v} 
        for k, v in all_text_units_lookup.items() 
        if v is not None and v.get("data") is not None and "content" in v["data"]
    ]

    if not all_text_units:
        logger.warning("No valid text units found")
        return []

    all_text_units = sorted(
        all_text_units, 
        key=lambda x: (x["order"], -x["relation_counts"])
    )

    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.naive_max_token_for_text_unit,
    )

    all_text_units = [t["data"] for t in all_text_units]
    return all_text_units


async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    all_related_edges = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_nbr_e_of_vertex(dp['entity_name']) for dp in node_datas]
    )

    all_edges = set()
    for this_edges in all_related_edges:
        all_edges.update([tuple(sorted(e)) for e in this_edges])
    all_edges = list(all_edges)
    all_edges_pack = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(e) for e in all_edges]
    )

    all_edges_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(e) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v !=[]
    ]

    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_relation_context,
    )
    return all_edges_data


async def _refine_visual_retrieval_query(
    query,
    query_param: QueryParam,
    global_config: dict,
):
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    query_rewrite_prompt = PROMPTS["query_rewrite_for_visual_retrieval"]
    query_rewrite_prompt = query_rewrite_prompt.format(query=query)
    final_result = await use_llm_func(query_rewrite_prompt)
    return final_result

# ------------------------------------VideoRAGOnly-------------------------------------------
async def _refine_entity_retrieval_query(
    query,
    query_param: QueryParam,
    global_config: dict,
):
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    query_rewrite_prompt = PROMPTS["query_rewrite_for_entity_retrieval"]
    query_rewrite_prompt = query_rewrite_prompt.format(query=query)
    final_result = await use_llm_func(query_rewrite_prompt)
    return final_result

async def _extract_keywords_query(
    query,
    query_param: QueryParam,
    global_config: dict,
):
    use_llm_func: callable = global_config["llm"]["cheap_model_func"]
    keywords_prompt = PROMPTS["keywords_extraction"]
    keywords_prompt = keywords_prompt.format(query=query)
    final_result = await use_llm_func(keywords_prompt)
    return final_result

async def _find_most_related_segments_from_entities(
    topk_chunks: int,
    node_datas: list[dict],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_graph_inst: BaseHypergraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in node_datas
    ]
    edges = await asyncio.gather(
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    )
    all_one_hop_nodes = set()
    for this_edges in edges:
        if not this_edges:
            continue
        all_one_hop_nodes.update([e[1] for e in this_edges])
    all_one_hop_nodes = list(all_one_hop_nodes)
    all_one_hop_nodes_data = await asyncio.gather(
        *[knowledge_graph_inst.get_node(e) for e in all_one_hop_nodes]
    )
    all_one_hop_text_units_lookup = {
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
        if v is not None
    }
    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
        for c_id in this_text_units:
            if c_id in all_text_units_lookup:
                continue
            relation_counts = 0
            for e in this_edges:
                if (
                    e[1] in all_one_hop_text_units_lookup
                    and c_id in all_one_hop_text_units_lookup[e[1]]
                ):
                    relation_counts += 1
            all_text_units_lookup[c_id] = {
                "data": await text_chunks_db.get_by_id(c_id),
                "order": index,
                "relation_counts": relation_counts,
            }
    if any([v is None for v in all_text_units_lookup.values()]):
        logger.warning("Text chunks are missing, maybe the storage is damaged")
    all_text_units = [
        {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
    ]
    sorted_text_units = sorted(
        all_text_units, key=lambda x: -x["relation_counts"]
    )[:topk_chunks]
    
    chunk_related_segments = set()
    for _chunk_data in sorted_text_units:
        for s_id in _chunk_data['data']['video_segment_id']:
            chunk_related_segments.add(s_id)
    
    return chunk_related_segments

async def _build_relation_query_context(
    keywords,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    """
    relation为核心构建实体查询上下文
    - keywards检索：查询的关键词 keywords 作为核心输入，主要基于该关键词从关系向量数据库中检索相关关系
    - relation检索起点：从关系向量数据库 relationships_vdb 开始检索，根据关键词找出相关关系，再基于这些关系获取实体和文本单元信息


    Args:
        keywords (str): 用于查询的关键词。
        knowledge_hypergraph_inst (BaseHypergraphStorage): 超图存储实例，用于获取关系和实体信息。
        entities_vdb (BaseVectorStorage): 实体向量数据库实例。
        relationships_vdb (BaseVectorStorage): 关系向量数据库实例，用于根据关键词查询相关关系。
        text_chunks_db (BaseKVStorage[TextChunkSchema]): 文本块键值存储实例，用于获取相关文本单元。
        query_param (QueryParam): 查询参数对象，包含如 top_k、max_token_for_relation_context 等参数。

    Returns:
        str | None: 包含实体、关系和文本单元信息的查询上下文，若未检索到关系则返回 None。
    """
    results = await relationships_vdb.query(keywords, top_k=query_param.top_k)

    if not len(results):
        return None, None, None

    edge_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(r['id_set']) for r in results]
    )

    if not all([n is not None for n in edge_datas]):
        logger.warning("Some edges are missing, maybe the storage is damaged")
    edge_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(e['id_set']) for e in results]
    )

    edge_datas = [
        {"id_set": k["id_set"], "rank": d, **v}
        for k, v, d in zip(results, edge_datas, edge_degree)
        if v is not None
    ]
    edge_datas = sorted(
        edge_datas, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    edge_datas = truncate_list_by_token_size(
        edge_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_relation_context,
    )

    use_entities = await _find_most_related_entities_from_relationships(
        edge_datas, query_param, knowledge_hypergraph_inst
    )
    use_text_units = await _find_most_related_text_unit_from_relationships(
        edge_datas, query_param, text_chunks_db, knowledge_hypergraph_inst
    )
    logger.info(
        f"relation query uses {len(use_entities)} entites, {len(edge_datas)} relations, {len(use_text_units)} text units"
    )
    relations_section_list = [
        ["id", "entity set", "description", "keywords", "weight", "rank"]
    ]
    for i, e in enumerate(edge_datas):
        relations_section_list.append(
            [
                i,
                e["id_set"],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list)

    entites_section_list = [["id", "entity", "type", "description", "additional properties", "rank"]]
    for i, n in enumerate(use_entities):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n.get("additional properties", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    conbine_relation_context =f"""
    -----Entities-----
    ```csv
    {entities_context}
    ```
    -----Relationships-----
    ```csv
    {relations_context}
    ```
    -----Sources-----
    ```csv
    {text_units_context}
    ```
    """

    return conbine_relation_context, entites_section_list, relations_section_list

# HyperRAG
async def _find_most_related_entities_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    entity_names = set()
    for e in edge_datas:
        for f in e["id_set"]:
            if await knowledge_hypergraph_inst.has_vertex(f):
                entity_names.add(f)

    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(entity_name) for entity_name in entity_names]
    )

    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(entity_name) for entity_name in entity_names]
    )

    node_datas = [
        {**n, "entity_name": k, "rank": d}
        for k, n, d in zip(entity_names, node_datas, node_degrees)
    ]

    node_datas = truncate_list_by_token_size(
        node_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_entity_context,
    )

    return node_datas

# HyperRAG
async def _find_most_related_text_unit_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in edge_datas
    ]

    all_text_units_lookup = {}

    for index, unit_list in enumerate(text_units):
        for c_id in unit_list:
            if c_id not in all_text_units_lookup:
                all_text_units_lookup[c_id] = {
                    "data": await text_chunks_db.get_by_id(c_id),
                    "order": index,
                }

    if any([v is None for v in all_text_units_lookup.values()]):
        logger.warning("Text chunks are missing, maybe the storage is damaged")
    all_text_units = [
        {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
    ]
    all_text_units = sorted(all_text_units, key=lambda x: x["order"])
    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.naive_max_token_for_text_unit,
    )
    all_text_units: list[TextChunkSchema] = [t["data"] for t in all_text_units]

    return all_text_units

def _combine_local_global_contexts(relation_context, entity_context):
    # Function to extract entities, relationships, and sources from context strings
    def extract_sections(context):
        entities_match = re.search(
            r"-----Entities-----\s*```csv\s*(.*?)\s*```", context, re.DOTALL
        )
        relationships_match = re.search(
            r"-----Relationships-----\s*```csv\s*(.*?)\s*```", context, re.DOTALL
        )
        sources_match = re.search(
            r"-----Sources-----\s*```csv\s*(.*?)\s*```", context, re.DOTALL
        )

        entities = entities_match.group(1) if entities_match else ""
        relationships = relationships_match.group(1) if relationships_match else ""
        sources = sources_match.group(1) if sources_match else ""

        return entities, relationships, sources

    # Extract sections from both contexts

    if relation_context is None:
        warnings.warn(
            "High Level context is None. Return empty High_Level entity/relationship/source"
        )
        hl_entities, hl_relationships, hl_sources = "", "", ""
    else:
        hl_entities, hl_relationships, hl_sources = extract_sections(relation_context)

    if entity_context is None:
        warnings.warn(
            "Low Level context is None. Return empty Low_Level entity/relationship/source"
        )
        ll_entities, ll_relationships, ll_sources = "", "", ""
    else:
        ll_entities, ll_relationships, ll_sources = extract_sections(entity_context)

    # Combine and deduplicate the entities
    combined_entities = process_combine_contexts(hl_entities, ll_entities)

    # Combine and deduplicate the relationships
    combined_relationships = process_combine_contexts(
        hl_relationships, ll_relationships
    )

    # Combine and deduplicate the sources
    combined_sources = process_combine_contexts(hl_sources, ll_sources)

    # Format the combined context
    conbined_context = f"""
    -----Entities-----
    ```csv
    {combined_entities}
    ```
    -----Relationships-----
    ```csv
    {combined_relationships}
    ```
    -----Sources-----
    ```csv
    {combined_sources}
    ```
    """
    return conbined_context, combined_entities, combined_relationships, combined_sources

async def _hyper_query_most_related_text_units(
    query,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
):
    '''
    return 格式
    {
    "id": str,                  # 实体在向量库中的唯一ID
    "similarity": float,        # 查询与该实体的相似度得分（用于排序）
    "embedding": List[float],   # 实体的向量嵌入（可选，取决于实现）
    "entity_name": str          # 实体名称（可能包含在 metadata 中）
    }
    '''
    ### 1. 重新构建Query上下文，提取关键词
    entity_context = None
    relation_context = None
    use_model_func = global_config["llm"]["cheap_model_func"] 

    kw_prompt_temp = PROMPTS["keywords_extraction"]
    kw_prompt = kw_prompt_temp.format(query=query)

    # 调用LLM获取用户Query中关键词提取结果
    result = await use_model_func(kw_prompt)

    try:
        # 区分出低/高级别关键词列表
        keywords_data = json.loads(result)
        entity_keywords = keywords_data.get("low_level_keywords", [])
        relation_keywords = keywords_data.get("high_level_keywords", [])
        entity_keywords = ", ".join(entity_keywords)
        relation_keywords = ", ".join(relation_keywords)
    except json.JSONDecodeError:
        try:
            result = (
                result.replace(kw_prompt[:-1], "")
                .replace("user", "")
                .replace("model", "")
                .strip()
            )
            result = "{" + result.split("{")[1].split("}")[0] + "}"
            keywords_data = json.loads(result)
            relation_keywords = keywords_data.get("high_level_keywords", [])
            entity_keywords = keywords_data.get("low_level_keywords", [])
            relation_keywords = ", ".join(relation_keywords)
            entity_keywords = ", ".join(entity_keywords)
        # Handle parsing error
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            return PROMPTS["fail_response"]
    """
    2. 根据关键词执行不同操作：
        ll_keywords: 基于低级别关键词查找信息
        hl_keywords: 基于高级别关键词定义主题信息
    """
    print(entity_keywords)
    merged_entity, merged_relation = [], []
    if entity_keywords:
        """
        low_level_context: 检索顶点及其一阶相邻超边
        high_level_context: 检索超边及其一阶相邻顶点
        """
        # 构建实体查询上下文，返回的节点就已经包含一阶相邻
        entity_context, ee_section_list, er_section_list = await _build_entity_query_context(
            entity_keywords,
            knowledge_hypergraph_inst,
            entities_vdb,
            text_chunks_db,
            query_param,
        )
        relation_context, re_section_list, rr_section_list = await _build_relation_query_context(
            entity_keywords,
            knowledge_hypergraph_inst,
            entities_vdb,
            relationships_vdb,
            text_chunks_db,
            query_param,
        )
        merged_entity = exec_merge_lists(ee_section_list, re_section_list, key_columns=[1])
        merged_relation = exec_merge_lists(rr_section_list, er_section_list, key_columns=[1])

    ### 3. 合并local query和global query的检索结果，以获取最终的检索信息
    conbined_context, combined_entities, combined_relationships, combined_sources = _combine_local_global_contexts(relation_context, entity_context)
    return conbined_context, merged_entity, merged_relation, combined_sources

## ----------------------------------HyperVideoRAG Main Area-----------------------------------
async def hypervideorag_query(
    query,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage, # hyperrag
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    chunks_vdb,
    video_path_db,
    video_segments,
    video_segment_feature_vdb,
    knowledge_graph_inst: BaseHypergraphStorage,
    query_param: QueryParam,
    global_config: dict,
) -> str:
    """
    执行视频相关的检索增强生成（RAG）查询。

    Args:
        query (str): 用户输入的查询语句。
        entities_vdb: 实体向量数据库实例。
        text_chunks_db: 文本块键值存储实例。
        chunks_vdb: 文本块向量数据库实例。
        video_path_db: 视频路径数据库实例。
        video_segments: 视频片段数据。
        video_segment_feature_vdb: 视频片段特征向量数据库实例。
        knowledge_graph_inst: 知识图谱实例。
        query_param (QueryParam): 查询参数对象。
        global_config (dict): 全局配置字典。

    Returns:
        str: LLM 生成的响应结果。
    """
    # 获取全局配置中指定的大语言模型调用函数
    use_model_func = global_config["llm"]["best_model_func"]
    query = query
    # --------------------- 朴素文本块检索 ---------------------
    # 1. 调用文本块向量数据库进行查询，获取前 top_k 个结果
    results = await chunks_vdb.query(query, top_k=query_param.top_k)
    # NOTE: I update here, not len results can also process
    # 若未检索到文本块，返回预设的失败响应
    if len(results):
        # pdb.set_trace()
        chunks_ids = [r["id"] for r in results] # 文本块 ID
        chunks = await text_chunks_db.get_by_ids(chunks_ids) # 获取文本块数据
        # 过滤掉None值的文本块
        chunks = [chunk for chunk in chunks if chunk is not None]

        maybe_trun_chunks = truncate_list_by_token_size( 
            chunks,
            key=lambda x: x["content"],
            max_token_size=query_param.naive_max_token_for_text_unit,
        )
        logger.info(f"Truncate {len(chunks)} to {len(maybe_trun_chunks)} chunks")
        section = "-----New Chunk-----\n".join([c["content"] for c in maybe_trun_chunks])
        retreived_chunk_context = section
    else:
        retreived_chunk_context = "No Content"
        
    
    # -------------------- 实体相关视频片段检索部分 --------------------
    # 优化用于实体检索的Query
    logger.info("related graph entity and relation retrieving.......")
    conbined_context, combined_entities, combined_relationships, combined_sources = await _hyper_query_most_related_text_units(
        query,
        knowledge_graph_inst,
        entities_vdb,
        relationships_vdb,
        text_chunks_db,
        query_param,
        global_config,
    )
    with QwenRerankerClient(model_name=f'/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen3-Reranker-0.6B') as reranker_client:
        if combined_entities:
            entity_retrieved_segments = await _find_most_related_entity_segmentIDs(
                reranker_client, query, global_config["retrieval_topk_chunks"], combined_entities, text_chunks_db, knowledge_graph_inst
            )
        else:
            entity_retrieved_segments = set()  
        if combined_relationships:
            relation_retrieved_segments = await _find_most_related_relation_segmentIDs(
                reranker_client, query, global_config["retrieval_topk_chunks"], combined_relationships, text_chunks_db, knowledge_graph_inst
            )
        else:
            relation_retrieved_segments = set()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    graph_retrieved_segments = entity_retrieved_segments.union(relation_retrieved_segments)
    logger.info("graph retrieved!")
    print("graph_retrieved_segments", graph_retrieved_segments)
    # -------------------- 视觉相关视频片段检索部分 --------------------
    # 对查询语句进行处理，得到用于视觉检索的查询语句
    query_for_visual_retrieval = await _refine_visual_retrieval_query(
        query,
        query_param,
        global_config,
    )
    # 从视频片段特征向量数据库中查询与处理后的查询语句相关的视频片段
    segment_results = await video_segment_feature_vdb.query(query_for_visual_retrieval)
    # 初始化视觉相关的视频片段集合
    visual_retrieved_segments = set()
    if len(segment_results):
        for n in segment_results:
            visual_retrieved_segments.add(n['__id__'])
    
    # 合并实体相关和视觉相关的视频片段集合，并排序
    print("visual_retrieved_segments", visual_retrieved_segments)
    retrieved_segments = list(graph_retrieved_segments.union(visual_retrieved_segments))
    retrieved_segments = sorted(
        retrieved_segments,
        key=lambda x: (
            '_'.join(x.split('_')[:-1]), # 视频名称
            eval(x.split('_')[-1]) # 片段索引
        )
    )
    print(graph_retrieved_segments)
    print(f"Retrieved Text Segments {graph_retrieved_segments}")
    print(query_for_visual_retrieval)
    print(f"Retrieved Visual Segments {visual_retrieved_segments}")
    
    already_processed = 0
    async def _filter_single_segment(knowledge: str, segment_key_dp: tuple[str, str]):
        """
        异步过滤单个视频片段，判断其是否与查询相关。

        Args:
            knowledge (str): 查询知识。
            segment_key_dp (tuple[str, str]): 包含视频片段键和内容的元组。

        Returns:
            tuple: 包含视频片段键和过滤结果的元组。
        """
        nonlocal use_model_func, already_processed
        segment_key = segment_key_dp[0]
        segment_content = segment_key_dp[1]
        # 获取过滤视频片段的提示模板
        filter_prompt = PROMPTS["filtering_segment"]
        # 将视频片段内容和查询知识填充到提示模板中
        filter_prompt = filter_prompt.format(caption=segment_content, knowledge=knowledge)
        # 调用大语言模型进行过滤判断
        result = await use_model_func(filter_prompt)
        already_processed += 1
        # 获取进度提示字符
        now_ticks = PROMPTS["process_tickers"][
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(
            f"{now_ticks} Checked {already_processed} segments\r",
            end="",
            flush=True,
        )
        return (segment_key, result)
    
    # 获取每个视频片段的粗略字幕
    rough_captions = {}
    for s_id in retrieved_segments:
        video_name = '_'.join(s_id.split('_')[:-1])
        index = s_id.split('_')[-1]
        rough_captions[s_id] = video_segments._data[video_name][index]["content"]
    # 异步过滤所有视频片段
    results = await asyncio.gather(
        *[_filter_single_segment(query, (s_id, rough_captions[s_id])) for s_id in rough_captions]
    )
    # 提取过滤后保留的视频片段键
    remain_segments = [x[0] for x in results if 'yes' in x[1].lower()]
    print(f"{len(remain_segments)} Video Segments remain after filtering")
    # 若过滤后没有保留的视频片段，则使用所有检索到的视频片段
    if len(remain_segments) == 0:
        print("Since no segments remain after filtering, we utilized all the retrieved segments.")
        remain_segments = retrieved_segments
    print(f"Remain segments {remain_segments}")
    
    # -------------------- 视频片段字幕生成部分 --------------------
    # 提取用于字幕生成的关键词
    keywords_for_caption = await _extract_keywords_query(
        query,
        query_param,
        global_config,
    )
    print(f"Keywords: {keywords_for_caption}")
    # 生成保留视频片段的字幕
    caption_model_path = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct"
    with CaptionModelManager(caption_model_path, "cuda:0") as (caption_model, caption_processer):
        caption_results = retrieved_segment_caption(
            caption_model,
            caption_processer,
            keywords_for_caption,
            remain_segments,
            video_path_db,
            video_segments,
            num_sampled_frames=global_config['fine_num_frames_per_segment']
        )
    # -------------------- 构建视频信息表格部分 --------------------
    # 初始化视频信息表格的表头
    text_units_section_list = [["video_name", "start_time", "end_time", "content"]]
    for s_id in caption_results:
        video_name = '_'.join(s_id.split('_')[:-1])
        index = s_id.split('_')[-1]
        # 获取视频片段的开始时间和结束时间
        start_time = eval(video_segments._data[video_name][index]["time"].split('-')[0])
        end_time = eval(video_segments._data[video_name][index]["time"].split('-')[1])
        # 将时间转换为 HH:MM:SS 格式
        start_time = f"{start_time // 3600}:{(start_time % 3600) // 60}:{start_time % 60}"
        end_time = f"{end_time // 3600}:{(end_time % 3600) // 60}:{end_time % 60}"
        text_units_section_list.append([video_name, start_time, end_time, caption_results[s_id]])
    # 将视频信息表格转换为 CSV 格式的字符串
    text_units_context = list_of_list_to_csv(text_units_section_list)

    # 构建检索到的视频上下文信息
    retreived_video_context = f"\n-----Retrieved Knowledge From Videos-----\n```csv\n{text_units_context}\n```\n"
    
    # 根据查询参数选择系统提示模板
    if query_param.wo_reference:
        sys_prompt_temp = PROMPTS["videorag_response_wo_reference"]
    else:
        sys_prompt_temp = PROMPTS["videorag_response"]
        
    # 将视频上下文信息、文本块上下文信息和响应类型填充到系统提示模板中
    sys_prompt = sys_prompt_temp.format(
        video_data=retreived_video_context,
        chunk_data=retreived_chunk_context,
        response_type=query_param.response_type
    )
    # 调用大语言模型生成响应
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def hypervideorag_query_multiple_choice(
    query,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage, # hyperrag
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    chunks_vdb,
    video_path_db,
    video_segments,
    video_segment_feature_vdb,
    knowledge_graph_inst: BaseHypergraphStorage,
    caption_model,
    caption_tokenizer,
    query_param: QueryParam,
    global_config: dict,
) -> str:
    """
    处理多项选择题的视频 RAG 查询函数，是 videorag_query 函数的修改版本。

    Args:
        query (str): 用户输入的多项选择题查询语句
        entities_vdb: 实体向量数据库实例
        relationships_vdb (BaseVectorStorage): 关系向量数据库实例
        text_chunks_db: 文本块键值存储实例
        chunks_vdb: 文本块向量数据库实例
        video_path_db: 视频路径数据库实例
        video_segments: 视频片段数据
        video_segment_feature_vdb: 视频片段特征向量数据库实例
        knowledge_graph_inst: 知识图谱实例
        caption_model: 字幕生成模型
        caption_tokenizer: 字幕生成模型的分词器
        query_param (QueryParam): 查询参数对象
        global_config (dict): 全局配置字典

    Returns:
        str: 包含答案和解释的 JSON 格式响应（handling multiple-choice queries）
    """
    use_model_func = global_config["llm"]["best_model_func"] # 获取理论llm调用函数
    query = query
    
    # --------------------- 朴素文本块检索 ---------------------
    # 1. 调用文本块向量数据库进行查询，获取前 top_k 个结果
    results = await chunks_vdb.query(query, top_k=query_param.top_k)
    # NOTE: I update here, not len results can also process
    # 若未检索到文本块，返回预设的失败响应
    if not len(results):
        return PROMPTS["fail_response"]
    if len(results):
        chunks_ids = [r["id"] for r in results] # 文本块 ID
        chunks = await text_chunks_db.get_by_ids(chunks_ids) # 获取文本块数据
        
        # 过滤掉None值的文本块
        chunks = [chunk for chunk in chunks if chunk is not None]
        print(chunks[0])

        maybe_trun_chunks = truncate_list_by_token_size( 
            chunks,
            key=lambda x: x["content"],
            max_token_size=query_param.naive_max_token_for_text_unit,
        )
        logger.info(f"Truncate {len(chunks)} to {len(maybe_trun_chunks)} chunks")
        section = "-----New Chunk-----\n".join([c["content"] for c in maybe_trun_chunks])
        retreived_chunk_context = section
    else:
        retreived_chunk_context = "No Content"
        
    # --------------------- 实体检索 ---------------------
    # 优化用于实体检索的Query
    logger.info("related graph entity and relation retrieving.......")
    conbined_context, combined_entities, combined_relationships, combined_sources = await _hyper_query_most_related_text_units(
        query,
        knowledge_graph_inst,
        entities_vdb,
        relationships_vdb,
        text_chunks_db,
        query_param,
        global_config,
    )
    
    with QwenRerankerClient(model_name='/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen3-Reranker-0.6B', use_flash_attention=True) as reranker_client:
        entity_retrieved_segments = await _find_most_related_entity_segmentIDs(
            reranker_client, query, global_config["retrieval_topk_chunks"], combined_entities, text_chunks_db, knowledge_graph_inst
        )

        relation_retrieved_segments = await _find_most_related_relation_segmentIDs(
            reranker_client, query, global_config["retrieval_topk_chunks"], combined_relationships, text_chunks_db, knowledge_graph_inst
        )
    graph_retrieved_segments = entity_retrieved_segments.union(relation_retrieved_segments)
    logger.info("graph retrieved!")
    # --------------------- 视觉检索 ---------------------
    # llm优化用于视觉检索的查询语句
    query_for_visual_retrieval = await _refine_visual_retrieval_query(
        query,
        query_param,
        global_config,
    )
    segment_results = await video_segment_feature_vdb.query(query_for_visual_retrieval)
    visual_retrieved_segments = set()
    if len(segment_results):
        for n in segment_results:
            visual_retrieved_segments.add(n['__id__'])
    
    # --------------------- 字幕处理 ---------------------
    # 合并实体检索和视觉检索到的视频片段
    retrieved_segments = list(graph_retrieved_segments.union(visual_retrieved_segments))
    retrieved_segments = sorted(
        retrieved_segments,
        key=lambda x: (
            '_'.join(x.split('_')[:-1]), # video_name
            eval(x.split('_')[-1]) # index
        )
    )

    print(query_for_visual_retrieval)
    print(f"Retrieved Visual Segments {visual_retrieved_segments}")
    
    already_processed = 0
    async def _filter_single_segment(knowledge: str, segment_key_dp: tuple[str, str]):
        """
        异步过滤单个视频片段，判断其是否与查询相关

        Args:
            knowledge (str): 用户查询语句。
            segment_key_dp (tuple[str, str]): 包含视频片段 ID 和内容的元组

        Returns:
            tuple[str, str]: 包含视频片段 ID 和过滤结果的元组
        """
        nonlocal use_model_func, already_processed
        segment_key = segment_key_dp[0]
        segment_content = segment_key_dp[1]
        filter_prompt = PROMPTS["filtering_segment"]
        filter_prompt = filter_prompt.format(caption=segment_content, knowledge=knowledge)
        result = await use_model_func(filter_prompt)
        already_processed += 1
        now_ticks = PROMPTS["process_tickers"][
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(
            f"{now_ticks} Checked {already_processed} segments\r",
            end="",
            flush=True,
        )
        return (segment_key, result)
    
    rough_captions = {}
    for s_id in retrieved_segments:
        video_name = '_'.join(s_id.split('_')[:-1]) # 提取视频名称和片段索引
        index = s_id.split('_')[-1]
        rough_captions[s_id] = video_segments._data[video_name][index]["content"]
    results = await asyncio.gather(
        *[_filter_single_segment(query, (s_id, rough_captions[s_id])) for s_id in rough_captions]
    )
    remain_segments = [x[0] for x in results if 'yes' in x[1].lower()] # 提取过滤结果为 'yes' 的视频片段 ID
    print(f"{len(remain_segments)} Video Segments remain after filtering")
    if len(remain_segments) == 0:
        print("Since no segments remain after filtering, we utilized all the retrieved segments.")
        remain_segments = retrieved_segments
    print(f"Remain segments {remain_segments}")
    
    # --------------------- 最终Caption生成 ---------------------
     # llm提取用于caption的keywords
    keywords_for_caption = await _extract_keywords_query(
        query,
        query_param,
        global_config,
    )
    print(f"Keywords: {keywords_for_caption}")
    # llm生成筛选出的视频片段最终Caption
    caption_results = retrieved_segment_caption(
        caption_model,
        caption_tokenizer,
        keywords_for_caption,
        remain_segments,
        video_path_db,
        video_segments,
        num_sampled_frames=global_config['fine_num_frames_per_segment']
    )

    # --------------------- 生成数据表格 ---------------------
    text_units_section_list = [["video_name", "start_time", "end_time", "content"]]
    for s_id in caption_results:
        video_name = '_'.join(s_id.split('_')[:-1])
        index = s_id.split('_')[-1]
        start_time = eval(video_segments._data[video_name][index]["time"].split('-')[0])
        end_time = eval(video_segments._data[video_name][index]["time"].split('-')[1])
        start_time = f"{start_time // 3600}:{(start_time % 3600) // 60}:{start_time % 60}"
        end_time = f"{end_time // 3600}:{(end_time % 3600) // 60}:{end_time % 60}"
        text_units_section_list.append([video_name, start_time, end_time, caption_results[s_id]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    # 生成从视频中检索到的知识上下文
    retreived_video_context = f"\n-----Retrieved Knowledge From Videos-----\n```csv\n{text_units_context}\n```\n"
    
    # NOTE: I update here to use a different prompt
    sys_prompt_temp = PROMPTS["videorag_response_for_multiple_choice_question"]
    sys_prompt = sys_prompt_temp.format(
        video_data=retreived_video_context,
        chunk_data=retreived_chunk_context,
        response_type=query_param.response_type
    )
    
    prompt_content = [retreived_video_context, retreived_chunk_context, query_param.response_type]
    tokenizer = AutoTokenizer.from_pretrained(f'/inspire/hdd/global_user/zhujialing-p-zhujialing/models/Qwen3-8B', trust_remote_code=True, local_files_only=True)
    sys_prompt = check_token_length(tokenizer, sys_prompt, 32768, sys_prompt_temp, prompt_content, use_model_func)
    
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
        use_cache=False,
    )
    # 确保输出格式正确
    while True:
        try:
            json_response = json.loads(response)
            assert "Answer" in json_response and "Explanation" in json_response
            return json_response
        except Exception as e:
            logger.info(f"Response is not valid JSON for query {query}. Found {e}. Retrying...")
            response = await use_model_func(
                query,
                system_prompt=sys_prompt,
                use_cache=False,
            )
    



