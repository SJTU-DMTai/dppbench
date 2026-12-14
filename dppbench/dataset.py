import importlib.util
import importlib.machinery
import inspect
import os
import re
import sys
import yaml
import numpy as np
import pandas as pd


def _class_to_module(class_name):
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()
    return s


_OP_SUBDIRS = (
    "integration", "cleaning", "preprocessing",
    "feature_engineering", "transformation",
)


def _resolve_op_path(operator_dir, module_name):
    """Locate <module_name>.py under operator_dir or any of its known subdirs.

    Returns (full_dotted_suffix, file_path) or (None, None) if not found.
    """
    root = os.path.join(operator_dir, f"{module_name}.py")
    if os.path.exists(root):
        return module_name, root
    for sub in _OP_SUBDIRS:
        candidate = os.path.join(operator_dir, sub, f"{module_name}.py")
        if os.path.exists(candidate):
            return f"{sub}.{module_name}", candidate
    return None, None


def _ensure_base_op_loaded(pkg_name, operator_dir):
    base_full = f"{pkg_name}.base_op"
    if base_full in sys.modules:
        return
    base_file = os.path.join(operator_dir, "base_op.py")
    base_spec = importlib.util.spec_from_file_location(base_full, base_file)
    base_mod = importlib.util.module_from_spec(base_spec)
    sys.modules[base_full] = base_mod
    base_spec.loader.exec_module(base_mod)


def _ensure_subpkg_registered(pkg_name, sub_pkg, operator_dir):
    sub_full = f"{pkg_name}.{sub_pkg}"
    if sub_full in sys.modules:
        return
    sub_spec = importlib.machinery.ModuleSpec(sub_full, loader=None, is_package=True)
    sub_module = importlib.util.module_from_spec(sub_spec)
    sub_module.__path__ = [os.path.join(operator_dir, sub_pkg)]
    sys.modules[sub_full] = sub_module


class BaseData:
    def __init__(self, name):
        self.name = name

    def load_data(self):
        raise NotImplementedError("load_data method not implemented")

    def set_model_config(self, cfg):
        self.model_cfg = cfg or {}

    def _protect_aggregate_target(self, df, op, op_name):
        from dppbench.feature_contracts import target_feature_errors
        configured_target = getattr(self, "target_col", None) or getattr(self, "model_cfg", {}).get("feature", {}).get("target_col")
        if op_name in {"CreateLagFeature", "CreateRollingFeature"} and op.target_col == configured_target:
            raise ValueError(f"{op_name} cannot read supervised targets under batch held-out evaluation")
        errors = target_feature_errors(op_name, vars(op), configured_target)
        if errors:
            raise ValueError("; ".join(errors))
        if op_name == "LabelEncode" and op.cols is None:
            op.exclude_cols = list(dict.fromkeys([*getattr(op, "exclude_cols", ()), configured_target,
                getattr(self, '_user_id_col', None), getattr(self, '_item_id_col', None),
                *[c for c, kind in getattr(self, 'col_types', {}).items() if kind == 'timestamp']]))
        target = getattr(self, "target_col", None) or getattr(self, "model_cfg", {}).get("feature", {}).get("target_col")
        if op_name in {"CreateLagFeature", "CreateRollingFeature"} and op.target_col == target:
            raise ValueError(f"{op_name} cannot read supervised targets under batch held-out evaluation")
        if op_name in {"ClipOutlier", "HandleOutlier", "ScaleFeature", "TransformPower"}:
            protected = {target, getattr(self, "id_col", None), getattr(self, "_sort_col", None), "__split__"}
            if op.cols is None:
                op.cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in protected]
            elif protected.intersection(op.cols):
                raise ValueError(f"{op_name} cannot transform protected target/ID/time columns")
        if op_name == "ConcatTable" and target in df.columns:
            for side in op.other_dfs:
                if target not in side.columns or side[target].isna().any():
                    raise ValueError("ConcatTable cannot append unlabeled auxiliary rows to supervised training data; use JoinTable")
        if op_name == "HandleMV":
            # KNN/iterative imputation otherwise conditions held-out features
            # on held-out labels, even when the imputer was fitted on train.
            if op.cols is None and op.method in ("knn", "iterative"):
                op.cols = [c for c in df.columns if c not in (target, "__split__")
                           and pd.api.types.is_numeric_dtype(df[c])]
            elif op.cols is not None and target in op.cols:
                raise ValueError("HandleMV cannot consume the supervised target")
        if op_name == "TargetEncode" and target in op.cols:
            raise ValueError("TargetEncode cannot encode the supervised target as a feature")
        if op_name == "JoinTable":
            # A supervised label in a lookup/aggregate table is still the
            # label, even when it arrived through an auxiliary branch.  Do
            # not allow JoinTable to turn it into target_aux (or overwrite
            # the main target through combine_first).
            for attr in ("aux_df", "user_df", "item_df"):
                side = getattr(op, attr, None)
                if isinstance(side, pd.DataFrame) and target in side.columns:
                    raise ValueError(
                        f"JoinTable cannot consume supervised target column {target!r} "
                        f"from auxiliary input {attr}"
                    )
        if op_name == "ReduceDimension":
            if op.cols and target in op.cols:
                raise ValueError("ReduceDimension cannot project the supervised target")
            op.target_col = target
        if op_name != "AggregateGroupFeature":
            return
        if target in op.group_cols or (op.agg_cols is not None and target in op.agg_cols):
            raise ValueError("AggregateGroupFeature cannot consume the supervised target")
        if op.agg_cols is None:
            op.agg_cols = [c for c in df.columns if c not in (target, "__split__") and df[c].dtype.kind in ("i", "u", "f")]

    @staticmethod
    def _require_training_rows(df, op_name):
        train = df[df["__split__"] == "train"] if "__split__" in df.columns else df
        if train.empty:
            raise ValueError(
                f"{op_name} removed all training rows; this candidate is infeasible. "
                "Held-out rows cannot be used to replace training data."
            )

    @staticmethod
    def _relation_dag_spec(config):
        dag = config.get("dag")
        if not isinstance(dag, dict):
            return None
        train = dag.get("train")
        if (
            isinstance(dag.get("sources"), list)
            and isinstance(dag.get("ops"), list)
            and isinstance(train, dict)
            and "prev" in train
        ):
            return dag
        return None

    @staticmethod
    def _relation_source_entry(entry):
        if isinstance(entry, str):
            return entry, None
        if isinstance(entry, dict):
            source_id = entry.get("id")
            table_name = (
                entry.get("table")
                or entry.get("df")
                or entry.get("source")
                or entry.get("name")
            )
            return source_id, table_name
        raise ValueError(f"Invalid relation DAG source entry {entry!r}")

    def _relation_dag_sources(self, spec, available_sources):
        sources = spec.get("sources")
        if not isinstance(sources, list):
            raise ValueError("Relation DAG sources must be a list")

        default_names = [name for name in available_sources if name != "train"]
        seen = set()
        source_ids = []
        source_tables = {}
        for entry in sources:
            source_id, table_name = self._relation_source_entry(entry)
            if not isinstance(source_id, str) or not re.fullmatch(r"s\d+", source_id):
                raise ValueError(
                    f"Relation DAG source id must match s<number>: {source_id!r}"
                )
            if source_id in seen:
                raise ValueError(f"Relation DAG source {source_id!r} is duplicated")

            if table_name is None:
                source_idx = int(source_id[1:])
                if source_idx < 0 or source_idx >= len(default_names):
                    raise ValueError(f"Relation DAG source {source_id!r} is unavailable")
                table_name = default_names[source_idx]
            if not isinstance(table_name, str) or table_name not in available_sources:
                raise ValueError(
                    f"Relation DAG source {source_id!r} references unavailable "
                    f"table {table_name!r}; available: {list(available_sources)}"
                )

            seen.add(source_id)
            source_ids.append(source_id)
            source_tables[source_id] = available_sources[table_name]
        return source_ids, source_tables

    def _normalise_relation_ref(self, ref, op_ids, source_ids):
        if ref == "train":
            return "train"
        if not isinstance(ref, str):
            raise ValueError(f"Invalid DAG node reference {ref!r}")
        if ref in source_ids or ref in op_ids:
            return ref
        raise ValueError(f"Invalid DAG node reference {ref!r}")

    def _relation_dag_ops(self, spec, source_ids):
        ops = spec.get("ops") or []
        if not isinstance(ops, list):
            raise ValueError("Relation DAG 'ops' must be a list")

        normalised = []
        seen = set()
        for idx, node in enumerate(ops):
            if not isinstance(node, dict) or "op" not in node:
                raise ValueError(f"Relation DAG op #{idx} must contain 'op'")
            op_id = node.get("id")
            if op_id is None:
                raise ValueError(f"Relation DAG op #{idx} must contain 'id'")
            if not isinstance(op_id, str) or not op_id:
                raise ValueError(f"Relation DAG op #{idx} has invalid id {op_id!r}")
            if op_id == "train":
                raise ValueError("Relation DAG op id cannot be 'train'")
            if op_id in source_ids:
                raise ValueError(
                    f"Relation DAG op id {op_id!r} conflicts with a source id"
                )
            if op_id in seen:
                raise ValueError(f"Relation DAG op id {op_id!r} is duplicated")
            step = dict(node)
            step["id"] = op_id
            seen.add(op_id)
            normalised.append(step)
        return normalised

    def _relation_dag_edges_from_prev(self, spec, ops, source_ids):
        op_ids = [step["id"] for step in ops]
        edges = []
        for step in ops:
            prev = step.get("prev")
            if not isinstance(prev, list) or not prev:
                raise ValueError(
                    f"Relation DAG op {step['id']!r} must contain non-empty prev"
                )
            for raw_src in prev:
                src = self._normalise_relation_ref(raw_src, op_ids, source_ids)
                if src == "train":
                    raise ValueError("Relation DAG op prev cannot reference train")
                edges.append((src, step["id"]))

        train = spec.get("train")
        train_prev = train.get("prev") if isinstance(train, dict) else None
        if not isinstance(train_prev, list) or len(train_prev) != 1:
            raise ValueError("Relation DAG train.prev must contain exactly one node")
        src = self._normalise_relation_ref(train_prev[0], op_ids, source_ids)
        if src == "train":
            raise ValueError("Relation DAG train.prev cannot reference train")
        edges.append((src, "train"))
        return edges

    def _toposort_relation_dag(self, op_ids, source_ids, edges):
        op_refs = list(op_ids)
        op_set = set(op_refs)
        source_set = set(source_ids)
        deps = {ref: set() for ref in op_refs}
        children = {ref: set() for ref in op_refs}
        incoming = {ref: [] for ref in op_refs}
        incoming["train"] = []

        for src, dst in edges:
            if src not in source_set and src not in op_set:
                raise ValueError(f"Relation DAG references unknown source node {src!r}")
            if dst != "train" and dst not in op_set:
                raise ValueError(f"Relation DAG references unknown destination {dst!r}")
            if dst == "train":
                incoming["train"].append(src)
            else:
                incoming[dst].append(src)
                if src in op_set:
                    deps[dst].add(src)
                    children[src].add(dst)

        if len(incoming["train"]) != 1:
            raise ValueError("Relation DAG must have exactly one edge into train")
        for ref in op_refs:
            if not incoming[ref]:
                raise ValueError(f"Relation DAG {ref} has no input edge")

        ready = [ref for ref in op_refs if not deps[ref]]
        order = []
        while ready:
            ref = ready.pop(0)
            order.append(ref)
            for child in sorted(children[ref]):
                deps[child].discard(ref)
                if not deps[child]:
                    ready.append(child)
        if len(order) != len(op_refs):
            raise ValueError("Relation DAG contains a cycle")

        reachable = set()
        for ref in order:
            if any(src in source_set or src in reachable for src in incoming[ref]):
                reachable.add(ref)
        if len(reachable) != len(op_refs):
            missing = sorted(set(op_refs) - reachable)
            raise ValueError(f"Relation DAG has nodes unreachable from sources: {missing}")

        reverse = {ref: [] for ref in op_refs + ["train"]}
        for src, dst in edges:
            reverse[dst].append(src)
        ancestors = set()
        stack = list(reverse["train"])
        while stack:
            ref = stack.pop()
            if ref in ancestors:
                continue
            ancestors.add(ref)
            if ref in op_set:
                stack.extend(reverse[ref])
        unused = sorted(set(op_refs) - ancestors)
        if unused:
            raise ValueError(f"Relation DAG has nodes disconnected from train: {unused}")

        return order, incoming

    def _bind_relation_secondary_inputs(self, op_cls, params, secondary_dfs, op_name):
        if not secondary_dfs:
            return params
        signature = inspect.signature(op_cls.__init__)
        accepted = set(signature.parameters)
        params = dict(params)

        if (
            params.get("method") == "rec"
            and "user_df" in accepted
            and "item_df" in accepted
        ):
            user_col = params.get("user_col", "user_id")
            item_col = params.get("item_col", "item_id")
            for side_df in secondary_dfs:
                if user_col in side_df.columns and "user_df" not in params:
                    params["user_df"] = side_df
                elif item_col in side_df.columns and "item_df" not in params:
                    params["item_df"] = side_df
                elif "item_df" not in params:
                    params["item_df"] = side_df
                elif "user_df" not in params:
                    params["user_df"] = side_df
                else:
                    raise ValueError(
                        f"Relation DAG op {op_name} received too many rec side inputs"
                    )
            return params

        if "other_dfs" in accepted:
            if "other_dfs" in params:
                raise ValueError(f"Relation DAG op {op_name} already sets other_dfs")
            params["other_dfs"] = secondary_dfs
        elif "aux_df" in accepted:
            if len(secondary_dfs) != 1:
                raise ValueError(
                    f"Relation DAG op {op_name} accepts one auxiliary input, "
                    f"but received {len(secondary_dfs)}"
                )
            if "aux_df" in params:
                raise ValueError(f"Relation DAG op {op_name} already sets aux_df")
            params["aux_df"] = secondary_dfs[0]
        else:
            raise ValueError(
                f"Relation DAG op {op_name} has {len(secondary_dfs) + 1} inputs, "
                "but its constructor does not accept aux_df or other_dfs"
            )
        return params

    def _run_relation_dag(self, config, available_sources, transform_fn):
        spec = self._relation_dag_spec(config)
        source_ids, source_tables = self._relation_dag_sources(spec, available_sources)
        ops = self._relation_dag_ops(spec, source_ids)
        op_ids = [step["id"] for step in ops]
        edges = self._relation_dag_edges_from_prev(spec, ops, source_ids)
        order, incoming = self._toposort_relation_dag(op_ids, source_ids, edges)
        values = dict(source_tables)
        del source_tables, available_sources
        remaining_uses = {}
        for src, _ in edges:
            remaining_uses[src] = remaining_uses.get(src, 0) + 1
        op_by_id = {step["id"]: step for step in ops}

        total = len(order)
        for step_no, ref in enumerate(order, start=1):
            step = op_by_id[ref]
            op_name = step["op"]
            input_dfs = [values[src] for src in incoming[ref]]
            raw_params = step.get("params", {}) or {}
            print(f"DAG params {ref} {op_name}: {raw_params}")
            params = {k: self._resolve_param(v) for k, v in raw_params.items()}

            from dppbench.time_applicability import resolve_time_params, TIME_OPS, HISTORY_OPS
            if op_name in TIME_OPS | HISTORY_OPS:
                from dppbench.tabular_contracts import dataset_key
                cfg = getattr(self, 'model_cfg', {}) or {}
                params, errors = resolve_time_params(op_name, params, dataset_key(self),
                    cfg.get('feature', {}).get('time_rules', {}),
                    cfg.get('history_protocol', cfg.get('tabular_history', {})),
                    getattr(self, 'target_col', None))
                if errors:
                    raise ValueError('; '.join(errors))
            op_cls = self._load_op(op_name)
            params = self._bind_relation_secondary_inputs(
                op_cls, params, input_dfs[1:], op_name
            )
            op = op_cls(**params)
            if op_name in HISTORY_OPS:
                from dppbench.time_applicability import declared_clock, declared_history
                history_config = declared_history(dataset_key(self), params,
                    cfg.get('history_protocol', cfg.get('tabular_history', {})))
                history_config.update(history_config.get('sources', {}).get(op.target_col, {}))
                clock_rules = dict(cfg.get('feature', {}).get('time_rules', {}))
                if history_config.get('time_rule'):
                    clock_rules[op.time_col] = history_config['time_rule']
                op._declared_history_rules = {c: declared_clock(dataset_key(self), c, clock_rules)
                    for c in (op.time_col, op.available_at_col) if c}
            df = input_dfs[0]
            # A labelled DAG branch is not an independent lookup table.
            # Reject ambiguous reuse rather than joining held-out labels back
            # into features or appending the same rows to every partition.
            if "__split__" in df.columns:
                for attr in ("aux_df", "user_df", "item_df", "other_dfs"):
                    sides = getattr(op, attr, None)
                    sides = sides if isinstance(sides, list) else [sides]
                    for side in sides:
                        if isinstance(side, pd.DataFrame) and "__split__" in side.columns:
                            raise ValueError(f"{op_name}: partitioned secondary inputs require explicit split-aware alignment")
            new_df = transform_fn(df, op, op_name)
            values[ref] = new_df
            print(
                f"DAG step {step_no}/{total}: {op_name} {ref}, "
                f"shape: {df.shape} -> {new_df.shape}"
            )
            # Retain shared branch outputs until their last consumer, rather
            # than keeping every full-size intermediate alive until the sink.
            for src in incoming[ref]:
                remaining_uses[src] -= 1
                if remaining_uses[src] == 0:
                    del values[src]
            del input_dfs, df, new_df, op, params

        sink_ref = incoming["train"][0]
        return values[sink_ref]

    @staticmethod
    def _std_test_dir(task_data_dir):
        """Return the conventional std-test directory next to the task's
        data folder. Each task data class sets ``self.data_dir``; the
        std_test artifacts live one level up (alongside ``data/``) in
        ``std_test/``.
        """
        if not task_data_dir:
            return None
        return os.path.join(os.path.dirname(task_data_dir), "std_test")


class RecData(BaseData):
    OPERATOR_DIR = os.path.join(os.path.dirname(__file__), "operators")

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    TEXT = "text"
    TIMESTAMP = "timestamp"
    NUMERIC_LIST = "numeric_list"
    CATEGORICAL_LIST = "categorical_list"

    VALID_COL_TYPES = {
        NUMERIC, CATEGORICAL, TEXT,
        TIMESTAMP, NUMERIC_LIST, CATEGORICAL_LIST,
    }

    def __init__(self, name):
        super().__init__(name)
        self.data_type = "rec data"
        self.interaction_df = None
        self.item_df = None
        self.user_df = None
        self.col_types = {}
        self._user_id_col = "user_id"
        self._item_id_col = "item_id"
        self._item_id_related_cols = []
        self._user_id_related_cols = []
        self._has_std_test = False
        self.std_test_negatives_df = None
        self.model_cfg = {}

    def set_model_config(self, cfg):
        self.model_cfg = cfg or {}

    def register_col_type(self, col_name, col_type):
        if col_type not in self.VALID_COL_TYPES:
            raise ValueError(
                f"Invalid col_type '{col_type}'. Must be one of {self.VALID_COL_TYPES}"
            )
        self.col_types[col_name] = col_type

    def register_col_types(self, type_map):
        for col_name, col_type in type_map.items():
            self.register_col_type(col_name, col_type)

    def _apply_label_rule(self, target_col, threshold=None,
                          positive_label=1, negative_label=0,
                          mode="ge"):
        """Freeze the binary label of the interaction table at data-load time.

        Modes:
          - "ge"   (default): df[target_col] >= threshold -> positive_label
          - "passthrough"   : assert values already subset of {pos,neg};
                              cast to int8.

        After this call, the target column is guaranteed to be int8 with
        values in {negative_label, positive_label}, and registered as
        CATEGORICAL so downstream embedding paths treat it as a label.
        """
        import numpy as np
        df = self.interaction_df
        if df is None or target_col not in df.columns:
            raise ValueError(
                f"_apply_label_rule: target_col={target_col!r} not found "
                f"in interaction_df"
            )
        if mode == "passthrough":
            vals = set(df[target_col].dropna().unique().tolist())
            assert vals.issubset({positive_label, negative_label}), (
                f"_apply_label_rule(passthrough) saw non-binary values: {vals}"
            )
            df[target_col] = df[target_col].astype("int8")
        elif mode == "ge":
            if threshold is None:
                raise ValueError("threshold required for mode='ge'")
            df[target_col] = np.where(
                df[target_col] >= threshold,
                positive_label, negative_label,
            ).astype("int8")
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        self.col_types[target_col] = self.CATEGORICAL

    def _apply_configured_label_rule(self, target_col, default_threshold=None,
                                     default_mode="ge"):
        rule_cfg = self.model_cfg.get("feature", {}).get("label_rule", {}) or {}
        mode = rule_cfg.get("mode", default_mode)
        threshold = rule_cfg.get("threshold", default_threshold)
        positive_label = rule_cfg.get("positive_label", 1)
        negative_label = rule_cfg.get("negative_label", 0)
        if not rule_cfg:
            raise ValueError(
                f"Missing feature.label_rule in model.yaml for rec target "
                f"'{target_col}'."
            )
        self._apply_label_rule(
            target_col,
            threshold=threshold,
            positive_label=positive_label,
            negative_label=negative_label,
            mode=mode,
        )

    def _remap_ids(self):
        from .rec_protocol import remap_training_categories
        remap_training_categories(self)

    def _resolve_param(self, value):
        if isinstance(value, str) and value.startswith("$"):
            attr = value[1:]
            if not hasattr(self, attr):
                raise ValueError(f"Unknown reference '{value}' in pipeline params")
            return getattr(self, attr)
        if isinstance(value, dict):
            return {k: self._resolve_param(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve_param(v) for v in value]
        return value

    def _load_op(self, op_name):
        pkg_name = "_dppbench_ops"
        if pkg_name not in sys.modules:
            pkg_spec = importlib.machinery.ModuleSpec(
                pkg_name, loader=None, is_package=True
            )
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [self.OPERATOR_DIR]
            sys.modules[pkg_name] = pkg_module

        module_name = _class_to_module(op_name)
        dotted_suffix, module_file = _resolve_op_path(self.OPERATOR_DIR, module_name)
        if module_file is None:
            raise ValueError(
                f"Operator '{op_name}' not found (expected module '{module_name}.py' "
                f"under any of {_OP_SUBDIRS})"
            )
        full_name = f"{pkg_name}.{dotted_suffix}"
        if full_name in sys.modules:
            return getattr(sys.modules[full_name], op_name)

        _ensure_base_op_loaded(pkg_name, self.OPERATOR_DIR)
        if "." in dotted_suffix:
            sub_pkg = dotted_suffix.rsplit(".", 1)[0]
            _ensure_subpkg_registered(pkg_name, sub_pkg, self.OPERATOR_DIR)

        spec = importlib.util.spec_from_file_location(
            full_name, module_file,
            submodule_search_locations=None,
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return getattr(module, op_name)

    def load_std_test_frozen(self):
        """Merge the frozen std-test interactions into ``self.interaction_df``.

        Looks for ``<task>/std_test/std_test.parquet`` and
        ``interaction_frozen.parquet``. When found:
          * If ``interaction_frozen.parquet`` exists, it replaces the
            current ``interaction_df`` (these are the rows with the
            std-test holdout already removed).
          * ``std_test.parquet`` contains held-out observed feedback or
            positives plus fixed sampled negatives, depending on the task,
            produced by ``scripts/build_std_test.py``. Rows are appended with
            ``__split__`` set to ``"std_test"`` so train-only ops leave
            them untouched.

        Returns ``True`` if a std-test was loaded.
        """
        std_dir = self._std_test_dir(getattr(self, "data_dir", None))
        if not std_dir or not os.path.isdir(std_dir):
            return False
        std_test_path = os.path.join(std_dir, "std_test.parquet")
        if not os.path.exists(std_test_path):
            return False

        frozen_path = os.path.join(std_dir, "interaction_frozen.parquet")
        if not os.path.exists(frozen_path):
            raise FileNotFoundError(f"Frozen test requires disjoint training artifact: {frozen_path}")
        self.interaction_df = pd.read_parquet(frozen_path)
        if "__split__" in self.interaction_df and not self.interaction_df["__split__"].eq("train").all():
            raise ValueError("Frozen recommendation training file contains held-out partitions")

        std_df = pd.read_parquet(std_test_path).copy()
        from .rec_protocol import assert_disjoint
        self.split_audit_ = assert_disjoint(self.interaction_df, std_df, self._user_id_col, self._item_id_col,
                                          self.model_cfg.get("feature", {}).get("time_col", "timestamp"))
        std_df["__split__"] = "std_test"

        # Freeze original training identities/types before held-out concat can
        # promote timestamp/label dtypes or add columns to the training frame.
        self._validation_prepared = False
        self._prepare_validation()
        base = self.interaction_df.copy()
        if "__split__" not in base.columns:
            base["__split__"] = "train"
        for c in std_df.columns:
            if c not in base.columns:
                base[c] = pd.NA
        for c in base.columns:
            if c not in std_df.columns:
                std_df[c] = pd.NA
        self.interaction_df = pd.concat(
            [base, std_df[base.columns]], ignore_index=True
        )
        self._rec_active_positions = np.concatenate([
            self._rec_active_positions, np.full(len(std_df), -1, dtype=np.int64)])

        self._has_std_test = True
        feat_cfg = self.model_cfg.get("feature", {}) if self.model_cfg else {}
        target_col = feat_cfg.get("target_col")
        n_total = len(std_df)
        if target_col and target_col in std_df.columns:
            label_rule = feat_cfg.get("label_rule", {}) or {}
            pos_lbl = label_rule.get("positive_label", 1)
            n_pos = int((std_df[target_col] == pos_lbl).sum())
            n_neg = n_total - n_pos
            print(
                f"  [std_test] loaded {n_pos} positive rows + {n_neg} negative rows"
            )
        else:
            print(f"  [std_test] loaded {n_total} held-out rows")
        return True

    def _filter_std_test_to_train_domain(self, std_test_df, train_df, op_name, op):
        filtered = std_test_df.copy()
        before = len(filtered)

        for col in (getattr(op, "user_col", None), getattr(op, "item_col", None)):
            if not col or col not in filtered.columns or col not in train_df.columns:
                continue
            allowed = set(train_df[col].dropna().unique())
            filtered = filtered[filtered[col].isin(allowed)]

        feat_cfg = self.model_cfg.get("feature", {}) if self.model_cfg else {}
        target_col = feat_cfg.get("target_col")
        label_rule = feat_cfg.get("label_rule", {}) or {}
        positive_label = label_rule.get("positive_label", 1)
        user_col = getattr(op, "user_col", None)
        if (
            target_col
            and user_col
            and target_col in filtered.columns
            and user_col in filtered.columns
        ):
            positives = filtered[filtered[target_col] == positive_label]
            positive_users = set(positives[user_col].dropna().unique())
            filtered = filtered[filtered[user_col].isin(positive_users)]

        dropped = before - len(filtered)
        if dropped > 0:
            print(
                f"  [std_test] op {op_name} removed {dropped} rows outside "
                "the filtered training domain"
            )
        return filtered.reset_index(drop=True)

    def _relation_dag_available_sources(self):
        sources = {}
        if self.interaction_df is not None:
            sources["interaction"] = self.interaction_df
        if self.user_df is not None:
            sources["user"] = self.user_df
        if self.item_df is not None:
            sources["item"] = self.item_df
        return sources

    def _run_pre_process_relation_dag(self, config):
        available_sources = self._relation_dag_available_sources()
        final_df = self._run_relation_dag(
            config, available_sources,
            lambda df, op, op_name: self._transform_rec_dag_df(df, op, op_name),
        )
        from .rec_time_context import EVENT_CONTEXT
        final_df = final_df.drop(columns=[EVENT_CONTEXT], errors='ignore')
        self.interaction_df = final_df
        self._require_training_rows(final_df, "Pipeline")
        self._remap_ids()

    def _transform_rec_dag_df(self, df, op, op_name):
        from .rec_time_context import EVENT_CONTEXT, preserve_event_context, event_context
        # Preserve the original event clock before a representation operator
        # replaces it. This metadata is never fitted or encoded.
        time_col = self.model_cfg.get('feature', {}).get('time_col', 'timestamp')
        from .feature_contracts import _names
        clock_writers = {'ParseDate', 'ParseNumber', 'CastType', 'RenameColumn',
                         'DropColumns', 'DiscretizeFeature', 'ScaleFeature',
                         'TransformPower', 'ClipOutlier', 'HandleOutlier'}
        self._protect_aggregate_target(df, op, op_name)
        if op_name in ('ParseDate', 'ExtractDateTimeFeature'):
            from .rec_time_context import time_rule
            op.time_rules = {c: (getattr(op, 'time_rules', {}).get(c) or time_rule(self, c))
                             for c in op.cols}
        # None-valued numeric selectors are resolved by the guard above.
        if op_name in clock_writers and time_col in _names(vars(op)) and time_col in df:
            df = preserve_event_context(df, self._user_id_col, time_col)
        has_context = EVENT_CONTEXT in df
        if has_context:
            # Inspect selectors, not fitted state (e.g. OneHot output_columns_
            # legitimately carries this passthrough field when replayed).
            from .feature_contracts import FEATURE_SELECTORS
            selectors = set(FEATURE_SELECTORS.get(op_name, ())) | {
                'cols', 'subset', 'by', 'feature_cols', 'key_col',
                'output_col', 'output_cols', 'seq_col'}
            if EVENT_CONTEXT in _names({key: getattr(op, key, None) for key in selectors}):
                raise ValueError('Operators cannot select recommendation event context metadata')
            if op_name == 'Deduplicate' and op.subset is None:
                # Execution metadata must not change duplicate equivalence.
                op.subset = [c for c in df if c not in (EVENT_CONTEXT, '__split__')]
            if op_name == 'LabelEncode' and op.cols is None:
                op.exclude_cols = [*getattr(op, 'exclude_cols', ()), EVENT_CONTEXT]
        if op_name == "RenameColumn":
            op.output_col_types = {new: self.col_types[old] for old, new in op.rename_map.items() if old in self.col_types}
            op.drop_col_types = list(op.rename_map)
        applies_to_std_test = getattr(op, "APPLIES_TO_STD_TEST", True)
        uses_train_history = getattr(op, "USES_TRAIN_HISTORY_FOR_STD_TEST", False)
        if op_name in {"AggregateGroupFeature", "CreateLagFeature", "CreateRollingFeature"}:
            from .rec_protocol import history_transform
            time_col = getattr(op, "time_col", None) or self.model_cfg.get("feature", {}).get("time_col")
            time_col = time_col or next((c for c, t in self.col_types.items() if t == self.TIMESTAMP and c in df), None)
            new_df = history_transform(df, op, time_col)
            op.output_col_types = {c: (self.col_types.get(op.target_col, self.NUMERIC)
                                      if op_name == "CreateLagFeature" else self.NUMERIC)
                                   for c in new_df if c not in df}
        elif "__split__" in df.columns and uses_train_history:
            reference = getattr(self, '_rec_history_reference', None)
            if op_name == 'CreateSequence' and reference is not None:
                from .rec_protocol import sequence_reference
                new_df = op.transform_with_history(df, sequence_reference(self, df, op))
            else:
                new_df = op.transform(df)
        elif "__split__" in df.columns:
            parts = []
            std_test_count = int((df["__split__"] == "std_test").sum())
            deferred_std_test = None
            transformed_train = None
            for split_name in ["train", "val", "test", "std_test"]:
                group = df[df["__split__"] == split_name]
                if len(group) == 0:
                    continue
                if split_name != "train" and not applies_to_std_test:
                    if split_name != "std_test":
                        parts.append(group)
                        continue
                    deferred_std_test = group
                    continue
                # Boolean selection already owns this partition. Removing only
                # metadata avoids copying every feature again via drop().
                group.pop("__split__")
                transformed = op.transform(group)
                if split_name == "train" and getattr(op, "FILTER_STD_TEST_TO_TRAIN_DOMAIN", False):
                    transformed_train = transformed
                # Avoid consolidating the whole wide table just to add metadata.
                transformed = transformed.copy(deep=False)
                # Fragmentation is intentional here: consolidation would duplicate
                # every dummy column. Adding one metadata column is inexpensive.
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                    transformed["__split__"] = split_name
                parts.append(transformed)
            if deferred_std_test is not None:
                if (
                    getattr(op, "FILTER_STD_TEST_TO_TRAIN_DOMAIN", False)
                    and transformed_train is not None
                ):
                    deferred_std_test = self._filter_std_test_to_train_domain(
                        deferred_std_test, transformed_train, op_name, op
                    )
                parts.append(deferred_std_test)
            from dppbench.memory import require_memory_headroom
            require_memory_headroom(sum(int(part.memory_usage(index=False, deep=False).sum())
                                        for part in parts), "rec.partition_concat")
            new_df = pd.concat(parts, ignore_index=True)
            parts.clear()
            transformed_train = deferred_std_test = None
            group = transformed = None
            if (
                std_test_count > 0
                and (new_df["__split__"] == "std_test").sum() == 0
                and not getattr(op, "FILTER_STD_TEST_TO_TRAIN_DOMAIN", False)
            ):
                print(
                    f"  [std_test] op {op_name} would drop all "
                    f"{std_test_count} std_test rows; "
                    "preserving them untouched."
                )
                new_df = pd.concat([new_df, df[df["__split__"] == "std_test"]], ignore_index=True)
        else:
            new_df = op.transform(df)

        if has_context:
            if EVENT_CONTEXT not in new_df:
                raise ValueError(f'{op_name} lost recommendation event context')
            event_context(new_df)
        if hasattr(op, 'output_col_types') and op.output_col_types:
            self.register_col_types(op.output_col_types)
        if hasattr(op, 'drop_col_types') and op.drop_col_types:
            for col_name in op.drop_col_types:
                self.col_types.pop(col_name, None)
        if "__split__" in df.columns:
            self._require_training_rows(new_df, op_name)
        imputers = list(df.attrs.get('_dppbench_history_imputers', ()))
        if op_name == 'HandleMV' and op.action == 'impute':
            import copy
            imputers.append(copy.deepcopy(op))
        if imputers:
            new_df.attrs['_dppbench_history_imputers'] = imputers
        return new_df

    def _prepare_validation(self):
        from .rec_partition import prepare_validation
        prepare_validation(self)

    def run_pre_process(self, yaml_path):
        if not self._has_std_test and not getattr(self, "_skip_std_test_loading", False):
            self.load_std_test_frozen()
        self._prepare_validation()
        with open(yaml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if self._relation_dag_spec(config) is None:
            raise ValueError(
                "Preprocessing YAML must use prev-only DAG schema: "
                "dag.sources, dag.ops[*].prev, and dag.train.prev"
            )
        self._run_pre_process_relation_dag(config)

    def split(self):
        """Return ``{"train": ..., "test": ...}``.

        ``test`` corresponds to the frozen holdout produced by
        ``scripts/build_std_test.py``. Train/validation membership is fixed
        before preprocessing and retained for ``train_and_evaluate``.
        """
        df = self.interaction_df.reset_index(drop=True)

        if "__split__" in df.columns:
            test = df[df["__split__"] == "std_test"].drop(columns="__split__").reset_index(drop=True)
            # Keep the fixed train/val marker until the model consumes it.
            train = df[df["__split__"].isin(["train", "val"])].reset_index(drop=True)
        else:
            test = df.iloc[0:0].copy()
            train = df

        # print(f"Data split: train_pool={len(train)}, test={len(test)}")
        return {"train": train, "test": test}


class TabularData(BaseData):
    OPERATOR_DIR = os.path.join(os.path.dirname(__file__), "operators")

    def __init__(self, name):
        super().__init__(name)
        self.data_type = "tabular data"
        self.train_df = None
        self.test_df = None
        self.target_col = None
        self.id_col = None
        self.auxiliary_dfs = {}
        self._has_std_test = False
        self._std_test_size = 0

    def _resolve_param(self, value):
        if isinstance(value, str) and value.startswith("$"):
            attr = value[1:]
            if attr in self.auxiliary_dfs:
                return self.auxiliary_dfs[attr]
            if not hasattr(self, attr):
                raise ValueError(f"Unknown reference '{value}' in pipeline params")
            return getattr(self, attr)
        if isinstance(value, dict):
            return {k: self._resolve_param(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve_param(v) for v in value]
        return value

    def _load_op(self, op_name):
        pkg_name = "_dppbench_tab_ops"
        if pkg_name not in sys.modules:
            pkg_spec = importlib.machinery.ModuleSpec(
                pkg_name, loader=None, is_package=True
            )
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [self.OPERATOR_DIR]
            sys.modules[pkg_name] = pkg_module

        module_name = _class_to_module(op_name)
        dotted_suffix, module_file = _resolve_op_path(self.OPERATOR_DIR, module_name)
        if module_file is None:
            raise ValueError(
                f"Operator '{op_name}' not found (expected module '{module_name}.py' "
                f"under any of {_OP_SUBDIRS})"
            )
        full_name = f"{pkg_name}.{dotted_suffix}"
        if full_name in sys.modules:
            return getattr(sys.modules[full_name], op_name)

        _ensure_base_op_loaded(pkg_name, self.OPERATOR_DIR)
        if "." in dotted_suffix:
            sub_pkg = dotted_suffix.rsplit(".", 1)[0]
            _ensure_subpkg_registered(pkg_name, sub_pkg, self.OPERATOR_DIR)

        spec = importlib.util.spec_from_file_location(
            full_name, module_file,
            submodule_search_locations=None,
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return getattr(module, op_name)

    def _normalize_frozen_frame(self, df):
        """Dataset-specific schema restoration before frozen-label checks."""
        return df

    def _read_frozen_training(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Frozen test requires disjoint training artifact: {path}")
        frame = self._normalize_frozen_frame(pd.read_parquet(path))
        if "__split__" in frame and not frame["__split__"].eq("train").all():
            raise ValueError("train_frozen.parquet contains non-training split markers")
        return frame

    def _finite_frozen_labels(self, frame, split_name):
        target_col = getattr(self, "target_col", None)
        if not target_col:
            return frame
        if target_col not in frame:
            raise ValueError(f"{split_name} is missing target column {target_col!r}")
        labels = pd.to_numeric(frame[target_col], errors="coerce")
        valid = labels.notna() & np.isfinite(labels)
        dropped = int((~valid).sum())
        if dropped:
            print(f"  [std_test] dropped {dropped} {split_name} rows without a finite {target_col} label")
        return frame.loc[valid].reset_index(drop=True)

    def load_std_test_frozen(self):
        """Replace ``self.train_df`` with the frozen training subset and
        attach the held-out std-test rows (with their original labels)
        as additional rows tagged by ``__split__ == "std_test"``.

        Looks for files under ``<task>/std_test/``:
          * ``train_frozen.parquet`` — training rows after holdout. If
            present, replaces ``self.train_df``.
          * ``std_test.parquet``   — REQUIRED for std-test activation.
            Concatenated to ``self.train_df`` with ``__split__='std_test'``.

        Returns ``True`` iff std-test was activated.
        """
        std_dir = self._std_test_dir(getattr(self, "data_dir", None))
        if not std_dir or not os.path.isdir(std_dir):
            return False
        std_test_path = os.path.join(std_dir, "std_test.parquet")
        if not os.path.exists(std_test_path):
            return False

        frozen_path = os.path.join(std_dir, "train_frozen.parquet")
        self.train_df = self._read_frozen_training(frozen_path)
        std_df = self._normalize_frozen_frame(pd.read_parquet(std_test_path))

        # Validate before any sampling/operator can drop or rewrite the ID.
        id_col = getattr(self, "id_col", None)
        if id_col and id_col in self.train_df and id_col in std_df:
            train_ids = set(self.train_df[id_col].dropna().astype(str))
            std_ids = set(std_df[id_col].dropna().astype(str))
            if train_ids & std_ids:
                raise ValueError(f"Frozen train/std_test overlap on {id_col!r}")
        target_col = getattr(self, "target_col", None)
        self.train_df = self._finite_frozen_labels(self.train_df, "frozen-train")
        std_df = self._finite_frozen_labels(std_df, "held-out")

        base = self.train_df.copy()
        if "__split__" not in base.columns:
            base["__split__"] = "train"
        std_df["__split__"] = "std_test"
        for c in std_df.columns:
            if c not in base.columns:
                base[c] = pd.NA
        for c in base.columns:
            if c not in std_df.columns:
                std_df[c] = pd.NA
        self.train_df = pd.concat(
            [base, std_df[base.columns]], ignore_index=True
        )
        self._has_std_test = True
        self._std_test_size = len(std_df)
        print(f"  [std_test] loaded {self._std_test_size} held-out rows; "
              f"train_file={os.path.abspath(frozen_path)}; "
              f"test_file={os.path.abspath(std_test_path)}")
        return True

    def _relation_dag_available_sources(self):
        sources = {}
        if self.train_df is not None:
            sources["main"] = self.train_df
            sources["train"] = self.train_df
        for name, df in self.auxiliary_dfs.items():
            if df is not None:
                sources[name] = df
        if self.test_df is not None:
            sources["test"] = self.test_df
        return sources

    def _run_pre_process_relation_dag(self, config):
        available_sources = self._relation_dag_available_sources()
        final_df = self._run_relation_dag(
            config, available_sources,
            lambda df, op, op_name: self._transform_tabular_dag_df(df, op, op_name),
        )
        self.train_df = final_df
        self._require_training_rows(final_df, "Pipeline")

    def _transform_tabular_dag_df(self, df, op, op_name):
        from dppbench.tabular_contracts import diagnostic_columns, time_rule
        # CorrectLabel is allowed to change training labels, but its marker is
        # bookkeeping. Remove it before ANY later transform, including defaults.
        df = df.drop(columns=[c for c in diagnostic_columns(df.columns, self.target_col)
                              if c not in ('__split__', 'sample_weight')], errors='ignore')
        if op_name in ('ParseDate', 'ExtractDateTimeFeature'):
            op.time_rules = {c: (getattr(op, 'time_rules', {}).get(c) or time_rule(self.name, c)) for c in op.cols}
        self._protect_aggregate_target(df, op, op_name)
        if op_name in ('CreateLagFeature', 'CreateRollingFeature'):
            from dppbench.tabular_history import transform_partitioned_history
            return transform_partitioned_history(self, df, op)
        if op_name == "AugmentMixup":
            task = (getattr(self, "model_cfg", {}) or {}).get("model_params", {}).get("task", "classification")
            op.task = "regression" if task == "regression" else "classification"
            op.exclude_cols = list(dict.fromkeys([
                *getattr(op, "exclude_cols", []), getattr(self, "id_col", None),
            ]))
        if op_name == "LabelEncode":
            # Row identity is bookkeeping, not a categorical model feature.
            op.exclude_cols = list(dict.fromkeys([
                *getattr(op, "exclude_cols", []), getattr(self, "id_col", None),
            ]))
        if op_name == "SelectFeature":
            # Dataset contract also covers existing YAMLs and other baseline
            # adapters, which may not have supplied graph metadata exclusions.
            required = getattr(self, "required_graph_columns", ())
            if required:
                missing = [c for c in required if c not in df.columns]
                if missing:
                    raise ValueError(f"SelectFeature input is missing graph metadata: {missing}")
                op.exclude_cols = list(dict.fromkeys([*op.exclude_cols, *required]))
        applies_to_std_test = getattr(op, "APPLIES_TO_STD_TEST", True)
        if "__split__" in df.columns:
            if getattr(op, "FIT_ON_TRAIN_ONLY", False):
                parts = []
                for split_name in ["train", "val", "test", "std_test"]:
                    group = df[df["__split__"] == split_name]
                    if len(group) == 0:
                        continue
                    if split_name != "train" and not applies_to_std_test:
                        parts.append(group.copy())
                        continue
                    g_body = group.drop(columns="__split__")
                    trans = op.transform(g_body).copy()
                    trans["__split__"] = split_name
                    parts.append(trans)
                new_df = pd.concat(parts, ignore_index=True)
            elif applies_to_std_test:
                # Equal row counts do not imply equal order (SortRows and
                # groupby/merge can reorder). Transform each partition once
                # and attach its marker to the actual output rows.
                parts = []
                for split_name in ["train", "val", "test", "std_test"]:
                    group = df[df["__split__"] == split_name]
                    if group.empty:
                        continue
                    trans = op.transform(group.drop(columns="__split__")).copy()
                    trans["__split__"] = split_name
                    parts.append(trans)
                new_df = pd.concat(parts, ignore_index=True)
            else:
                std_part = df[df["__split__"] != "train"].copy()
                other_part = df[df["__split__"] == "train"]
                other_body = other_part.drop(columns="__split__")
                new_other = op.transform(other_body).copy()
                if "__split__" not in new_other.columns:
                    new_other["__split__"] = "train"
                new_df = pd.concat([new_other, std_part], ignore_index=True)
        else:
            new_df = op.transform(df)
        if "__split__" in df.columns:
            self._require_training_rows(new_df, op_name)
        if op_name == 'CorrectLabel':
            new_df = new_df.drop(columns=[op.mask_col], errors='ignore')
        return new_df

    def run_pre_process(self, yaml_path):
        if not self._has_std_test and not getattr(self, "_skip_std_test_loading", False):
            if getattr(self, "_search_include_std_test", True):
                self.load_std_test_frozen()
            else:
                directory = self._std_test_dir(getattr(self, "data_dir", None))
                if directory:
                    frozen_path = os.path.join(directory, "train_frozen.parquet")
                    if os.path.isfile(frozen_path) or os.path.isfile(os.path.join(directory, "std_test.parquet")):
                        self.train_df = self._finite_frozen_labels(
                            self._read_frozen_training(frozen_path), "frozen-train")
                        self._skip_std_test_loading = True
        self._prepare_validation()
        with open(yaml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if self._relation_dag_spec(config) is None:
            raise ValueError(
                "Preprocessing YAML must use prev-only DAG schema: "
                "dag.sources, dag.ops[*].prev, and dag.train.prev"
            )
        self._run_pre_process_relation_dag(config)

    def split(self, val_ratio=0.2, seed=42):
        prepared = self._prepared_splits()
        if prepared is not None:
            return prepared
        from sklearn.model_selection import train_test_split
        df = self.train_df

        std_test = None
        if "__split__" in df.columns and (df["__split__"] == "std_test").any():
            std_test = df[df["__split__"] == "std_test"].drop(columns="__split__").reset_index(drop=True)
            df = df[df["__split__"] != "std_test"].drop(columns="__split__").reset_index(drop=True)

        train_cfg = getattr(self, "model_cfg", {}).get("train", {})
        stratify = df[self.target_col] if self.target_col and train_cfg.get("stratify_validation", True) else None
        train, val = train_test_split(
            df, test_size=val_ratio, random_state=seed,
            stratify=stratify,
        )
        train = train.reset_index(drop=True)
        val = val.reset_index(drop=True)
        print(
            f"Split: train={len(train)}, val={len(val)}, "
            f"test={len(self.test_df) if self.test_df is not None else 0}"
            + (f", std_test={len(std_test)}" if std_test is not None else "")
        )
        out = {"train": train, "val": val, "test": self.test_df}
        if std_test is not None:
            out["std_test"] = std_test
        return out

    def _prepared_splits(self):
        """Read partitions fixed before preprocessing, never split duplicates."""
        if not getattr(self, "_validation_prepared", False):
            return None
        df = self.train_df
        if "__split__" not in df:
            raise ValueError("Preprocessing lost the fixed split marker")
        out = {"test": self.test_df}
        for name in ("train", "val", "std_test"):
            part = df.loc[df["__split__"] == name].drop(columns="__split__").reset_index(drop=True)
            if name in ("train", "val") and part.empty:
                raise ValueError(f"Preprocessing removed the entire {name} partition")
            if name != "std_test" or not part.empty:
                out[name] = part

        # A preprocessing operator must not be able to silently recreate a
        # frozen row in another partition.  This is intentionally checked on
        # the task's declared row identifier only; repeated user/entity keys
        # are valid for relational and recommendation data.
        id_col = getattr(self, "id_col", None)
        if id_col and id_col in df.columns:
            ids = {
                name: set(df.loc[df["__split__"] == name, id_col].dropna().tolist())
                for name in ("train", "val", "std_test")
            }
            for left, right in (("train", "val"), ("train", "std_test"), ("val", "std_test")):
                overlap = ids[left] & ids[right]
                if overlap:
                    raise ValueError(
                        f"Preprocessing created cross-partition {id_col!r} overlap "
                        f"between {left} and {right}: {len(overlap)} ids"
                    )
        return out

    def _prepare_validation(self):
        if getattr(self, "_validation_prepared", False) or hasattr(self, "build_graph"):
            return
        cfg = getattr(self, "model_cfg", {}).get("train", {})
        # Dispatch to the task's original split (including chronological splits).
        splits = self.split(val_ratio=cfg.get("val_ratio", 0.2), seed=cfg.get("seed", 42))
        from dppbench.tabular_contracts import fixed_search_view, prepare_references
        if not hasattr(self, 'build_graph'):
            splits = fixed_search_view(self, splits, getattr(self, '_tabular_search_small_n', 0),
                                       getattr(self, '_tabular_search_seed', cfg.get('seed', 42)))
            prepare_references(self, splits['train'])
        parts = []
        for name in ("train", "val", "std_test"):
            frame = splits.get(name)
            if frame is not None:
                parts.append(frame.assign(__split__=name))
        self.train_df = pd.concat(parts, ignore_index=True)
        self._validation_prepared = True
        print(f"[split-before-preprocess] train={len(splits['train'])}, "
              f"val={len(splits['val'])}, std_test={len(splits.get('std_test', []))}")
