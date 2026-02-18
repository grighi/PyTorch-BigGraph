#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.txt file in the root directory of this source tree.

import argparse
from itertools import chain
from typing import List

import pyarrow as pa
import pyarrow.parquet as pq

from torchbiggraph.checkpoint_manager import CheckpointManager
from torchbiggraph.config import ConfigFileLoader, ConfigSchema
from torchbiggraph.graph_storages import (
    AbstractEntityStorage,
    AbstractRelationTypeStorage,
    ENTITY_STORAGES,
    RELATION_TYPE_STORAGES,
)
from torchbiggraph.model import MultiRelationEmbedder, make_model


def make_parquet(
    config: ConfigSchema,
    entities_output: str,
    relation_types_output: str,
) -> None:
    print("Loading relation types and entities...")
    entity_storage = ENTITY_STORAGES.make_instance(config.entity_path)
    relation_type_storage = RELATION_TYPE_STORAGES.make_instance(config.entity_path)

    print("Initializing model...")
    model = make_model(config)

    print("Loading model checkpoint...")
    checkpoint_manager = CheckpointManager(config.checkpoint_path)
    state_dict, _ = checkpoint_manager.read_model()
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)

    make_parquet_for_entities(
        model,
        checkpoint_manager,
        entity_storage,
        entities_output,
    )
    make_parquet_for_relation_types(
        model,
        relation_type_storage,
        relation_types_output,
    )


def make_parquet_for_entities(
    model: MultiRelationEmbedder,
    checkpoint_manager: CheckpointManager,
    entity_storage: AbstractEntityStorage,
    output_path: str,
) -> None:
    print("Writing entity embeddings...")

    names: List[str] = []
    embeddings_list: List[List[float]] = []

    for ent_t_name, ent_t_config in model.entities.items():
        for partition in range(ent_t_config.num_partitions):
            print(
                f"Reading embeddings for entity type {ent_t_name} partition "
                f"{partition} from checkpoint..."
            )
            entities = entity_storage.load_names(ent_t_name, partition)
            embeddings, _ = checkpoint_manager.read(ent_t_name, partition)

            if model.global_embs is not None:
                embeddings += model.global_embs[model.EMB_PREFIX + ent_t_name]

            print(
                f"Collecting embeddings for entity type {ent_t_name} partition "
                f"{partition}..."
            )
            for ix in range(len(embeddings)):
                names.append(entities[ix])
                embeddings_list.append(embeddings[ix].tolist())
                if (ix + 1) % 5000 == 0:
                    print(f"- Processed {ix+1}/{len(embeddings)} entities so far...")
            print(f"- Processed all {len(embeddings)} entities")

    table = pa.table(
        {
            "name": pa.array(names, type=pa.string()),
            "embedding": pa.array(embeddings_list, type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, output_path)
    print(f"Done exporting entity data to {output_path}")


def make_parquet_for_relation_types(
    model: MultiRelationEmbedder,
    relation_type_storage: AbstractRelationTypeStorage,
    output_path: str,
) -> None:
    print("Writing relation type parameters...")

    names: List[str] = []
    sides: List[str] = []
    op_names: List[str] = []
    param_names: List[str] = []
    shapes: List[str] = []
    values_list: List[List[float]] = []

    relation_types = relation_type_storage.load_names()
    if model.num_dynamic_rels > 0:
        rel_t_config, = model.relations
        op_name = rel_t_config.operator
        lhs_operator, = model.lhs_operators
        rhs_operator, = model.rhs_operators
        for side, operator in [("lhs", lhs_operator), ("rhs", rhs_operator)]:
            for param_name, all_params in operator.named_parameters():
                for rel_t_name, param in zip(relation_types, all_params):
                    shape = "x".join(f"{d}" for d in param.shape)
                    names.append(rel_t_name)
                    sides.append(side)
                    op_names.append(op_name)
                    param_names.append(param_name)
                    shapes.append(shape)
                    values_list.append(param.flatten().tolist())
    else:
        for rel_t_name, rel_t_config, operator \
                in zip(relation_types, model.relations, model.rhs_operators):
            if rel_t_name != rel_t_config.name:
                raise ValueError(
                    f"Mismatch in relation names: got {rel_t_name} in the "
                    f"dictionary and {rel_t_config.name} in the config."
                )
            op_name = rel_t_config.operator
            for param_name, param in operator.named_parameters():
                shape = "x".join(f"{d}" for d in param.shape)
                names.append(rel_t_name)
                sides.append("rhs")
                op_names.append(op_name)
                param_names.append(param_name)
                shapes.append(shape)
                values_list.append(param.flatten().tolist())

    table = pa.table(
        {
            "name": pa.array(names, type=pa.string()),
            "side": pa.array(sides, type=pa.string()),
            "operator": pa.array(op_names, type=pa.string()),
            "param_name": pa.array(param_names, type=pa.string()),
            "shape": pa.array(shapes, type=pa.string()),
            "values": pa.array(values_list, type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, output_path)
    print(f"Done exporting relation type data to {output_path}")


def main():
    config_help = '\n\nConfig parameters:\n\n' + '\n'.join(ConfigSchema.help())
    parser = argparse.ArgumentParser(
        epilog=config_help,
        # Needed to preserve line wraps in epilog.
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('config', help="Path to config file")
    parser.add_argument('-p', '--param', action='append', nargs='*')
    parser.add_argument('--entities-output', required=True,
                        help="Output path for entity embeddings Parquet file")
    parser.add_argument('--relation-types-output', required=True,
                        help="Output path for relation type parameters Parquet file")
    opt = parser.parse_args()

    if opt.param is not None:
        overrides = chain.from_iterable(opt.param)  # flatten
    else:
        overrides = None
    loader = ConfigFileLoader()
    config = loader.load_config(opt.config, overrides)

    make_parquet(
        config,
        opt.entities_output,
        opt.relation_types_output,
    )


if __name__ == "__main__":
    main()
