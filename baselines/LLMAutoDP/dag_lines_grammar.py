"""Constrain the wire format while leaving DAG semantics to the evaluator."""

_DAG_RULES = r'''
dag-line ::= "{" ws "\"dag\"" ws ":" ws dag ws "}"
dag ::= "{" ws "\"sources\"" ws ":" ws sources ws "," ws "\"ops\"" ws ":" ws ops ws "," ws "\"train\"" ws ":" ws train ws "}"
sources ::= "[" ws source (ws "," ws source)* ws "]"
source ::= "{" ws "\"id\"" ws ":" ws string ws "," ws "\"table\"" ws ":" ws string ws "}"
ops ::= "[" ws (op (ws "," ws op)*)? ws "]"
op ::= "{" ws "\"id\"" ws ":" ws string ws "," ws "\"op\"" ws ":" ws string ws "," ws "\"prev\"" ws ":" ws refs (ws "," ws "\"params\"" ws ":" ws object)? ws "}"
train ::= "{" ws "\"prev\"" ws ":" ws "[" ws string ws "]" ws "}"
refs ::= "[" ws string (ws "," ws string)* ws "]"
object ::= "{" ws (pair (ws "," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
array ::= "[" ws (value (ws "," ws value)*)? ws "]"
value ::= object | array | string | number | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
hex ::= [0-9a-fA-F]
ws ::= [ \t]*
'''


def dag_lines_grammar(count):
    """Accept exactly count one-line DAGs, or one explicit stop message."""
    group = r' "\n" '.join(["dag-line"] * count)
    return f'root ::= ({group}) | "{{\\"stop\\":true}}"\n' + _DAG_RULES


def dag_array_grammar(count):
    """Accept a bare array with exactly count DAGs, or [] to stop."""
    group = ' ws "," ws '.join(["dag"] * count)
    return f'root ::= "[" ws ({group})? ws "]"\n' + _DAG_RULES
