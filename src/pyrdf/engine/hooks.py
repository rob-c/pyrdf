"""Host extension hooks for ``pyrdf.engine`` (errors, ROOT I/O, formula dialect, stdio, plugins)."""

from __future__ import annotations

import sys
from typing import Any

from pyformula.errors import FormulaError as _BaseFormulaError
from pyformula.functions import CASTS as _DEFAULT_CASTS
from pyformula.functions import FUNCTIONS as _DEFAULT_FUNCTIONS

__all__ = [
    "use_error_types",
    "use_plugin_lookup",
    "use_stdio",
    "use_formula_hooks",
    "use_io_hooks",
    "use_remote_hooks",
    "unsupported_error",
    "formula_error",
    "formula_error_types",
    "plugin_lookup",
    "printf",
    "formula_functions",
    "formula_casts",
    "open_root",
    "create_root",
    "update_root",
    "tree_spec_of",
    "vector_branch",
    "tree_types",
    "chain_types",
    "root_file_types",
    "expand_chain",
    "tree_names_cls",
    "remote_pattern",
    "remote_fetch",
]


class UnsupportedFeatureError(NotImplementedError):
    """Raised when an RDataFrame operation requires an unsupported or unwired feature."""


class FormulaError(_BaseFormulaError):
    """Raised when an RDataFrame expression is invalid."""


class Unvariable(UnsupportedFeatureError):
    """A booked result that cannot be booked again for each variation of its columns."""

    def __init__(self, helper: str, lacking: str = "MakeNew") -> None:
        super().__init__(
            f"the result of {helper} cannot be varied: making it again for each variation "
            f"needs a {lacking} method, which it has none of; book the action on each "
            "variation's values instead"
        )
        self.helper = helper
        self.lacking = lacking


class UnknownColumns(FormulaError):
    """Names given for columns that a frame has no column called, refused together."""

    def __init__(self, names: Any, refusal: str) -> None:
        super().__init__(refusal, min(names))
        self.names = sorted(names)


_UNSUPPORTED_ERROR: type[Exception] = UnsupportedFeatureError
_FORMULA_ERROR: type[Exception] = FormulaError
_UNVARIABLE_ERROR: type[Unvariable] = Unvariable
_UNKNOWN_COLUMNS_ERROR: type[UnknownColumns] = UnknownColumns
_PLUGIN_LOOKUP: Any = None
_PRINTF: Any = None
_FORMULA_FUNCTIONS: dict[str, Any] = dict(_DEFAULT_FUNCTIONS)
_FORMULA_CASTS: dict[str, Any] = dict(_DEFAULT_CASTS)

_OPEN_ROOT: Any = None
_CREATE_ROOT: Any = None
_UPDATE_ROOT: Any = None
_TREE_SPEC_OF: Any = None
_VECTOR_BRANCH: Any = None
_TTREE_CLS: Any = None
_CHAIN_CLS: Any = None
_ROOT_FILE_CLS: Any = None
_EXPAND_CHAIN: Any = None
_TREE_NAMES_CLS: Any = None
_REMOTE_PATTERN: Any = None
_REMOTE_FETCH: Any = None
_WORKER_BOOTSTRAP: str | None = None


def use_error_types(
    unsupported_error_type: type[Exception] | None = None,
    formula_error_type: type[Exception] | None = None,
    unvariable_error_type: type[Unvariable] | None = None,
    unknown_columns_error_type: type[UnknownColumns] | None = None,
) -> None:
    """Install host exception classes for ``pyrdf.engine``."""
    global _UNSUPPORTED_ERROR, _FORMULA_ERROR, _UNVARIABLE_ERROR, _UNKNOWN_COLUMNS_ERROR
    if unsupported_error_type is not None:
        _UNSUPPORTED_ERROR = unsupported_error_type
    if formula_error_type is not None:
        _FORMULA_ERROR = formula_error_type
    if unvariable_error_type is not None:
        _UNVARIABLE_ERROR = unvariable_error_type
    if unknown_columns_error_type is not None:
        _UNKNOWN_COLUMNS_ERROR = unknown_columns_error_type


def unvariable(helper: str, lacking: str = "MakeNew") -> Unvariable:
    return _UNVARIABLE_ERROR(helper, lacking)


def unknown_columns(names: Any, refusal: str) -> UnknownColumns:
    return _UNKNOWN_COLUMNS_ERROR(names, refusal)


def unsupported_error(message: str) -> Exception:
    return _UNSUPPORTED_ERROR(message)


def formula_error(message: str, name: str | None = None) -> Exception:
    cls: Any = _FORMULA_ERROR
    if name is not None:
        return cls(message, name=name)
    return cls(message)


def formula_error_types() -> tuple[type[Exception], ...]:
    return (_BaseFormulaError, FormulaError, _FORMULA_ERROR)


def use_plugin_lookup(fn: Any) -> None:
    global _PLUGIN_LOOKUP
    _PLUGIN_LOOKUP = fn


def plugin_lookup(point: str, name: str = "default") -> Any:
    if _PLUGIN_LOOKUP is not None:
        return _PLUGIN_LOOKUP(point, name)
    return None


def use_stdio(printf_fn: Any) -> None:
    global _PRINTF
    _PRINTF = printf_fn


def printf(fmt: str, *args: Any) -> None:
    if _PRINTF is not None:
        _PRINTF(fmt, *args)
        return
    sys.stdout.write((fmt % args) if args else fmt)


def use_formula_hooks(
    *,
    functions: dict[str, Any] | None = None,
    casts: dict[str, Any] | None = None,
) -> None:
    if functions is not None:
        _FORMULA_FUNCTIONS.update(functions)
        fn_mod = sys.modules.get("pyrdf.engine.functions")
        if fn_mod is not None and hasattr(fn_mod, "register_functions"):
            fn_mod.register_functions(functions)
    if casts is not None:
        _FORMULA_CASTS.update(casts)
        lang_mod = sys.modules.get("pyrdf.engine.language")
        if lang_mod is not None and hasattr(lang_mod, "register_casts"):
            lang_mod.register_casts(casts)


def formula_functions() -> dict[str, Any]:
    return _FORMULA_FUNCTIONS


def formula_casts() -> dict[str, Any]:
    return _FORMULA_CASTS


def use_io_hooks(
    *,
    open_root: Any = None,
    create: Any = None,
    update: Any = None,
    tree_spec_of: Any = None,
    vector_branch: Any = None,
    ttree_cls: Any = None,
    chain_cls: Any = None,
    root_file_cls: Any = None,
    expand_chain: Any = None,
    tree_names_cls: Any = None,
) -> None:
    global _OPEN_ROOT, _CREATE_ROOT, _UPDATE_ROOT, _TREE_SPEC_OF, _VECTOR_BRANCH
    global _TTREE_CLS, _CHAIN_CLS, _ROOT_FILE_CLS, _EXPAND_CHAIN, _TREE_NAMES_CLS
    if open_root is not None:
        _OPEN_ROOT = open_root
    if create is not None:
        _CREATE_ROOT = create
    if update is not None:
        _UPDATE_ROOT = update
    if tree_spec_of is not None:
        _TREE_SPEC_OF = tree_spec_of
    if vector_branch is not None:
        _VECTOR_BRANCH = vector_branch
    if ttree_cls is not None:
        _TTREE_CLS = ttree_cls
    if chain_cls is not None:
        _CHAIN_CLS = chain_cls
        src_mod = sys.modules.get("pyrdf.engine.sources")
        if src_mod is not None:
            src_mod.Chain = chain_cls
    if root_file_cls is not None:
        _ROOT_FILE_CLS = root_file_cls
    if expand_chain is not None:
        _EXPAND_CHAIN = expand_chain
    if tree_names_cls is not None:
        _TREE_NAMES_CLS = tree_names_cls


def _need_io(name: str, fn: Any) -> Any:
    if fn is not None:
        return fn
    raise unsupported_error(
        f"ROOT TTree/TFile operation {name!r} requires a host ROOT I/O provider registered via "
        "pyrdf.engine.hooks.use_io_hooks() (installed automatically by xrdroot)."
    )


def open_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("open_root", _OPEN_ROOT)(*args, **kwargs)


def create_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("create", _CREATE_ROOT)(*args, **kwargs)


def update_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("update", _UPDATE_ROOT)(*args, **kwargs)


def tree_spec_of(*args: Any, **kwargs: Any) -> Any:
    return _need_io("spec_of", _TREE_SPEC_OF)(*args, **kwargs)


def vector_branch(*args: Any, **kwargs: Any) -> Any:
    return _need_io("Vector", _VECTOR_BRANCH)(*args, **kwargs)


def tree_types() -> tuple[type[Any], ...]:
    return (_TTREE_CLS,) if _TTREE_CLS is not None else ()


def chain_types() -> tuple[type[Any], ...]:
    return (_CHAIN_CLS,) if _CHAIN_CLS is not None else ()


def root_file_types() -> tuple[type[Any], ...]:
    return (_ROOT_FILE_CLS,) if _ROOT_FILE_CLS is not None else ()


def expand_chain(*args: Any, **kwargs: Any) -> Any:
    if _EXPAND_CHAIN is not None:
        return _EXPAND_CHAIN(*args, **kwargs)
    return list(args[0]) if args else []


def tree_names_cls() -> Any:
    return _need_io("TreeNames", _TREE_NAMES_CLS)


def use_remote_hooks(*, pattern: Any = None, fetch: Any = None) -> None:
    global _REMOTE_PATTERN, _REMOTE_FETCH
    if pattern is not None:
        _REMOTE_PATTERN = pattern
    if fetch is not None:
        _REMOTE_FETCH = fetch


def remote_pattern() -> Any:
    return _REMOTE_PATTERN


def remote_fetch(*args: Any, **kwargs: Any) -> Any:
    return _need_io("remote.fetch", _REMOTE_FETCH)(*args, **kwargs)


def use_worker_bootstrap(module_name: str | None) -> None:
    """Register a host module imported in spawned worker processes before unpickling plans."""
    global _WORKER_BOOTSTRAP
    _WORKER_BOOTSTRAP = module_name


def worker_bootstrap() -> str | None:
    return _WORKER_BOOTSTRAP
