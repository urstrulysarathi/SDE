
import ast
import math
import keyword

from sde.calculator import ScientificCalculator


class ScientificExpressionEngine:

    MAX_LENGTH = 256
    MAX_NODES = 64

    CONSTANTS = {
        "pi",
        "e"
    }

    FUNCTIONS = {
        "sqrt",
        "sin",
        "cos",
        "exp",
        "log",
        "abs"
    }

    FUNCTION_ALIASES = {
        "ln": "log"
    }

    BINARY_OPERATORS = (
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow
    )

    UNARY_OPERATORS = (
        ast.UAdd,
        ast.USub
    )

    def __init__(self, targets=None):

        self.targets = set(
            targets if targets is not None else {
                "mu",
                "mu_m3_s2",
                "parameter",
                "result"
            }
        )

        self.calculator = ScientificCalculator()

    # -----------------------------------------
    # Mathematical notation normalisation
    # -----------------------------------------

    def normalize_notation(self, expression):

        if not isinstance(expression, str):

            raise ValueError(
                "Expected a string"
            )

        if len(expression) > self.MAX_LENGTH:

            raise ValueError(
                "Expression too long"
            )

        expression = expression.strip()

        if not expression:

            raise ValueError(
                "Empty expression"
            )

        # Conventional mathematical notation:
        # x^2 becomes x**2.
        #
        # Bitwise XOR is not supported by SEE.

        expression = expression.replace(
            "^",
            "**"
        )

        if len(expression) > self.MAX_LENGTH:

            raise ValueError(
                "Normalized expression too long"
            )

        return expression

    # -----------------------------------------
    # Restricted AST parsing
    # -----------------------------------------

    def parse(self, expression):

        expression = self.normalize_notation(
            expression
        )

        try:

            module = ast.parse(
                expression,
                mode="exec"
            )

        except SyntaxError as error:

            raise ValueError(
                "Invalid mathematical syntax"
            ) from error

        if sum(
            1 for _ in ast.walk(module)
        ) > self.MAX_NODES:

            raise ValueError(
                "Expression too complex"
            )

        if len(module.body) != 1:

            raise ValueError(
                "Only one statement permitted"
            )

        statement = module.body[0]

        if isinstance(statement, ast.Expr):

            return statement.value

        if isinstance(statement, ast.Assign):

            if (
                len(statement.targets) != 1
                or not isinstance(
                    statement.targets[0],
                    ast.Name
                )
                or statement.targets[0].id
                    not in self.targets
            ):

                raise ValueError(
                    "Unsupported assignment"
                )

            return statement.value

        raise ValueError(
            "Unsupported statement"
        )

    # -----------------------------------------
    # Variable binding validation
    # -----------------------------------------

    def validate_bindings(self, bindings):

        if not isinstance(bindings, dict):

            raise ValueError(
                "Bindings must be a dictionary"
            )

        validated = {}

        reserved = (
            self.CONSTANTS
            | self.FUNCTIONS
            | set(self.FUNCTION_ALIASES)
            | {"math"}
        )

        for name, value in bindings.items():

            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or keyword.iskeyword(name)
                or name.startswith("_")
                or name in reserved
            ):

                raise ValueError(
                    f"Invalid variable name: {name}"
                )

            if (
                type(value) not in (int, float)
                or abs(value) > 1e100
                or not math.isfinite(value)
            ):

                raise ValueError(
                    f"Invalid variable value: {name}"
                )

            validated[name] = value

        return validated

    # -----------------------------------------
    # AST normalisation and validation
    # -----------------------------------------

    def normalize_node(self, node, variables):

        # Numeric constants

        if isinstance(node, ast.Constant):

            value = node.value

            if (
                type(value) not in (int, float)
                or abs(value) > 1e100
                or not math.isfinite(value)
            ):

                raise ValueError(
                    "Unsupported constant"
                )

            return ast.Constant(
                value=value
            )

        # Mathematical constants and variables

        if isinstance(node, ast.Name):

            if (
                node.id not in self.CONSTANTS
                and node.id not in variables
            ):

                raise ValueError(
                    f"Unknown variable: {node.id}"
                )

            return ast.Name(
                id=node.id,
                ctx=ast.Load()
            )

        # Allow math.pi and math.e only

        if isinstance(node, ast.Attribute):

            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "math"
                and node.attr in self.CONSTANTS
            ):

                return ast.Name(
                    id=node.attr,
                    ctx=ast.Load()
                )

            raise ValueError(
                "Unsupported attribute"
            )

        # Binary mathematical operators

        if isinstance(node, ast.BinOp):

            if not isinstance(
                node.op,
                self.BINARY_OPERATORS
            ):

                raise ValueError(
                    "Unsupported operator. "
                    "Use +, -, *, / or **."
                )

            return ast.BinOp(
                left=self.normalize_node(
                    node.left,
                    variables
                ),
                op=node.op,
                right=self.normalize_node(
                    node.right,
                    variables
                )
            )

        # Unary mathematical operators

        if isinstance(node, ast.UnaryOp):

            if not isinstance(
                node.op,
                self.UNARY_OPERATORS
            ):

                raise ValueError(
                    "Unsupported unary operator"
                )

            return ast.UnaryOp(
                op=node.op,
                operand=self.normalize_node(
                    node.operand,
                    variables
                )
            )

        # Restricted mathematical functions

        if isinstance(node, ast.Call):

            if (
                len(node.args) != 1
                or node.keywords
            ):

                raise ValueError(
                    "Expected one positional argument"
                )

            if isinstance(node.func, ast.Name):

                function_name = node.func.id

            elif (
                isinstance(
                    node.func,
                    ast.Attribute
                )
                and isinstance(
                    node.func.value,
                    ast.Name
                )
                and node.func.value.id == "math"
            ):

                function_name = node.func.attr

            else:

                raise ValueError(
                    "Unsupported function"
                )

            # ---------------------------------
            # SEE V2: Scientific function aliases
            # ---------------------------------
            #
            # ln(x)      -> log(x)
            # math.ln(x) -> log(x)
            #
            # Normalisation occurs at AST level.
            # The function whitelist remains active.

            function_name = self.FUNCTION_ALIASES.get(
                function_name,
                function_name
            )

            if function_name not in self.FUNCTIONS:

                raise ValueError(
                    f"Unsupported function: "
                    f"{function_name}"
                )

            return ast.Call(
                func=ast.Name(
                    id=function_name,
                    ctx=ast.Load()
                ),
                args=[
                    self.normalize_node(
                        node.args[0],
                        variables
                    )
                ],
                keywords=[]
            )

        # Reject all other Python constructs

        raise ValueError(
            "Unsupported expression"
        )

    # -----------------------------------------
    # Expression normalisation
    # -----------------------------------------

    def normalize(self, expression, variables=()):

        variables = set(variables)

        node = self.parse(expression)

        normalized = self.normalize_node(
            node,
            variables
        )

        normalized = ast.fix_missing_locations(
            normalized
        )

        return ast.unparse(normalized)

    # -----------------------------------------
    # Hypothesis fingerprinting
    # -----------------------------------------

    def fingerprint(self, expression, variables=()):

        normalized = self.normalize(
            expression,
            variables
        )

        tree = ast.parse(
            normalized,
            mode="eval"
        )

        return ast.dump(
            tree,
            include_attributes=False
        )

    # -----------------------------------------
    # Bind observations to mathematical variables
    # -----------------------------------------

    def bind(self, expression, bindings):

        bindings = self.validate_bindings(
            bindings
        )

        normalized = self.normalize(
            expression,
            bindings.keys()
        )

        tree = ast.parse(
            normalized,
            mode="eval"
        )

        class BindVariables(ast.NodeTransformer):

            def visit_Name(self, node):

                if node.id in bindings:

                    return ast.copy_location(
                        ast.Constant(
                            value=bindings[node.id]
                        ),
                        node
                    )

                return node

        bound = BindVariables().visit(tree)

        bound = ast.fix_missing_locations(
            bound
        )

        return ast.unparse(bound)

    # -----------------------------------------
    # Restricted scientific evaluation
    # -----------------------------------------

    def evaluate(self, expression, bindings=None):

        if bindings is None:

            bindings = {}

        bound_expression = self.bind(
            expression,
            bindings
        )

        return self.calculator.calculate(
            bound_expression
        )
