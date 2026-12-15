
import math

from sde.physical import DOMAINS


class ScientificDomainRegistry:

    ALIASES = {
        "orbital": {
            "r": "radius_m",
            "T": "period_s"
        },
        "mechanics": {
            "F": "force_N",
            "a": "acceleration_m_s2"
        },
        "thermodynamics": {
            "Q": "heat_J",
            "m": "mass_kg",
            "dT": "temperature_change_K"
        },
        "kinetics": {
            "t": "time_s",
            "A0": "initial_mol_L",
            "A": "concentration_mol_L"
        }
    }

    TARGETS = {
        "orbital": "mu",
        "mechanics": "m",
        "thermodynamics": "c",
        "kinetics": "k"
    }

    @staticmethod
    def valid_number(value):

        return (
            type(value) in (int, float)
            and abs(value) <= 1e100
            and math.isfinite(value)
        )

    def get(self, domain):

        if (
            not isinstance(domain, str)
            or domain not in DOMAINS
        ):

            raise ValueError(
                "Unknown scientific domain"
            )

        spec = DOMAINS[domain]

        return {
            "domain": domain,
            "inputs": [
                {
                    "name": name,
                    "minimum": lo,
                    "maximum": hi
                }
                for name, lo, hi in spec.inputs
            ],
            "output": spec.output,
            "parameter": spec.parameter,
            "bounds": list(spec.bounds),
            "aliases": dict(
                self.ALIASES[domain]
            ),
            "assignment_targets": [
                self.TARGETS[domain],
                spec.parameter,
                "parameter",
                "result"
            ]
        }

    def domains(self):

        return tuple(DOMAINS.keys())

    def variables(self, domain):

        config = self.get(domain)

        names = [
            item["name"]
            for item in config["inputs"]
        ]

        names.append(config["output"])

        names.extend(
            config["aliases"].keys()
        )

        return tuple(names)

    def validate_observation(
        self,
        domain,
        observation
    ):

        config = self.get(domain)

        if not isinstance(observation, dict):

            raise ValueError(
                "Invalid observation"
            )

        inputs = observation.get("inputs")
        output = observation.get("output")

        if (
            not isinstance(inputs, (list, tuple))
            or len(inputs) != len(config["inputs"])
        ):

            raise ValueError(
                "Invalid input dimensions"
            )

        for value, definition in zip(
            inputs,
            config["inputs"]
        ):

            if (
                not self.valid_number(value)
                or not definition["minimum"]
                    <= value
                    <= definition["maximum"]
            ):

                raise ValueError(
                    "Input outside permitted bounds"
                )

        if (
            not self.valid_number(output)
            or output <= 0
        ):

            raise ValueError(
                "Invalid measured output"
            )

        return {
            "inputs": [
                float(value)
                for value in inputs
            ],
            "output": float(output)
        }

    def bindings(self, domain, observation):

        config = self.get(domain)

        observation = self.validate_observation(
            domain,
            observation
        )

        bindings = {}

        for definition, value in zip(
            config["inputs"],
            observation["inputs"]
        ):

            bindings[definition["name"]] = value

        bindings[config["output"]] = (
            observation["output"]
        )

        for alias, name in (
            config["aliases"].items()
        ):

            bindings[alias] = bindings[name]

        return bindings

    def prepare(self, domain, observations):

        self.get(domain)

        if (
            not isinstance(
                observations,
                (list, tuple)
            )
            or not 3 <= len(observations) <= 64
        ):

            raise ValueError(
                "Expected 3 to 64 observations"
            )

        validated = [
            self.validate_observation(
                domain,
                observation
            )
            for observation in observations
        ]

        return {
            "observations": validated,
            "samples": [
                self.bindings(domain, observation)
                for observation in validated
            ]
        }
