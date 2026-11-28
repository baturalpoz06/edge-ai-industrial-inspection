"""Validate immutable power results across driver-only source revisions."""
import ast
import json
from pathlib import Path
from multicategory.state import digest,inspect_stage,Inconsistent


def numerical_ast(text):
    tree=ast.parse(text)
    body=[n for n in tree.body if not (isinstance(n,ast.FunctionDef) and n.name=='main') and not (isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))]
    return ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False)


def validate_power(directory,spec,source,root):
    r=inspect_stage(directory)
    if r is None:raise Inconsistent('Power stage missing receipt')
    actual=digest(source)
    if r['source_sha256']!=actual:
        archived=Path(root)/'power-source-archive'/(r['source_sha256']+'.py')
        if not archived.is_file() or digest(archived)!=r['source_sha256'] or numerical_ast(archived.read_text())!=numerical_ast(Path(source).read_text()):raise Inconsistent('Power numerical source identity changed')
    if json.loads((Path(directory)/'specification.json').read_text())!=spec or json.loads((Path(directory)/'result.json').read_text())['specification']!=spec:raise Inconsistent('Power specification changed')
    return r
