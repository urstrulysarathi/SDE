
import ast
import math
import operator


class ScientificCalculator:

    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    CONSTANTS = {
        "pi": math.pi,
        "e": math.e,
    }

    FUNCTIONS = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "exp": math.exp,
        "log": math.log,
        "abs": abs,
    }

    def calculate(self, expression):
        if not isinstance(expression, str):
            raise ValueError("Expression must be a string")

        if len(expression) > 256:
            raise ValueError("Expression too long")

        tree = ast.parse(expression, mode="eval")

        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Expression too complex")

        return self._check(self._evaluate(tree.body))

    def _check(self, value):
        if type(value) not in (int, float):
            raise ValueError("Invalid numerical result")

        if abs(value) > 1e100 or not math.isfinite(value):
            raise ValueError("Numerical limit exceeded")

        return float(value)

    def _evaluate(self, node):
        if isinstance(node, ast.Constant):
            return self._check(node.value)

        if isinstance(node, ast.Name):
            if node.id in self.CONSTANTS:
                return self.CONSTANTS[node.id]

        if isinstance(node, ast.BinOp):
            op = type(node.op)

            if op not in self.OPERATORS:
                raise ValueError("Unsupported operator")

            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            if op is ast.Pow and abs(right) > 100:
                raise ValueError("Exponent limit exceeded")

            return self._check(
                self.OPERATORS[op](left, right)
            )

        if isinstance(node, ast.UnaryOp):
            op = type(node.op)

            if op in self.OPERATORS:
                return self._check(
                    self.OPERATORS[op](
                        self._evaluate(node.operand)
                    )
                )

        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in self.FUNCTIONS
                and len(node.args) == 1
                and not node.keywords
            ):
                return self._check(
                    self.FUNCTIONS[node.func.id](
                        self._evaluate(node.args[0])
                    )
                )

        raise ValueError("Unsupported expression")
