"""The main class for the Assembly Digraph API.

All the functions used for the computation of the assembly digraph.
"""

import sys
import time
import json
import math
import itertools
import networkx as nx
from loguru import logger


from pycaalp.gapp.checks import check_one_assembly_policy, get_num_connected_subgraphs
from pycaalp.gapp.read_write import read_graph_from_json
from pycaalp.gapp.file_formats import assembly_digraph_to_dict, save_to_pkl

from pycaalp.gapp.freedom_matrices import (
    assign_fm_cs_to_main_graph,
    init_trafo_mats,
    complete_collision_check,
    COLLISION_METHODS,
)

from pycaalp.gapp.paths import calculate_num_simple_paths
from pycaalp.gapp.paths import set_blended_weights as _set_blended

from pycaalp.gapp.filtering import (
    normalize_attributes,
    find_adaptive_protected_edges,
    filter_assembly_digraph_edges,
)

from pycaalp.gapp.paths import calculate_sum_of_sh_path_weights


def remove_unreachable_states(digraph: nx.DiGraph) -> nx.DiGraph:
    """Remove the states that cannot be reached from the empty start "0_1".

    The digraph is built from the finished assembly backwards, and states without
    an edge towards it are dropped on the way. With the collision check, a state
    can still have no edge into it from the start (every way of adding its last
    part collides). No assembly sequence passes through such a state, so it and
    its edges are removed. Without the collision check there are none.
    """
    if "0_1" not in digraph:
        raise ValueError(
            "No feasible assembly sequence: the collision check rejects every"
            " first joint."
        )
    reachable = nx.descendants(digraph, "0_1") | {"0_1"}
    unreachable = [node for node in digraph if node not in reachable]
    if unreachable:
        num_edges = digraph.number_of_edges()
        digraph.remove_nodes_from(unreachable)
        logger.debug(
            f"Removed {len(unreachable)} unreachable states and"
            f" {num_edges - digraph.number_of_edges()} edges"
        )
    return digraph


class AssemblyDigraph:
    """Main class for the Assembly Digraph API.
    This class contains all the functions needed to compute the assembly digraph with the
    option of using degree of freedom matrices.
    """

    def __init__(
        self,
        file_name: str = None,
        graph: nx.Graph = None,
        dfm_file=None,
        w_tech=0.25,
        w_hand=0.25,
        w_tol=0.25,
        w_mass=0.25,
        w_bal=0.5,
        reduction_percentage=0,
        pkl_save_format: str = "dict",
        log_format: str = None,
        one_assembly_policy=True,
        num_par_ass=1,
        num_phases: int = 3,
        lambda_balance: float = 0.5,
        collision_method: str = "directions",
    ):
        """Create an nx graph from a file or from a given graph, otherwise graph is None.

        Args:
            file_name: JSON file name with data of assembly parts and possibly
                some attributes, e.g., technology, sensibility.
            graph: NetworkX graph containing part to be assembled.
            dfm_file: JSON file name with DFM and coordinate system per joint.
            w_tech: Technology weight.
            w_hand: Handling weight.
            w_tol: Tolerance weight.
            w_mass: Mass weight.
            reduction_percentage: Edge reduction (%) for the assembly directed graph reduction.
            pkl_save_format: Format of the pkl file: "dict" or "class".
            log_format: Logger format: "SET_OUT"(already set before the class creation),
                or loguru "INFO", "DEBUG".
            num_par_ass: Number of subassemblies allowed at the same time
                (with one_assembly_policy). NOTE: only 1 and 2 work: the check
                allows 0, 1 or exactly num_par_ass subassemblies, so with 3 or
                more the states that join two of them are missing and the digraph
                construction fails (KeyError). Allowing every count up to
                num_par_ass would fix it.
            collision_method: DFM collision check, "directions" (default: a
                common free direction at all joints of the new part; needs a
                DFM file with free directions, such as
                data/assembly_2/assembly_2_dfm_v2.json), "jms" (the check of
                the JMS paper results) or "notes". Used only with dfm_file.
        """
        if file_name is not None:
            if not isinstance(file_name, str):
                raise ValueError("file_name must be a string path to a JSON file")
            if not file_name.endswith(".json"):
                raise ValueError(f"file_name must end with '.json', got: {file_name}")
            graph = read_graph_from_json(file_name)
        elif graph is None:
            raise ValueError(
                "Provide either file_name (JSON path) or a pre-built graph"
            )

        # Check if the graph is empty, fully connected and obeys the one assembly policy
        if graph is None:
            raise ValueError("No graph found")
        if not nx.is_connected(graph):
            raise ValueError("The graph is not connected.")
        if not check_one_assembly_policy(graph):
            raise ValueError("The graph consists of multiple subassemblies.")

        # Normalize graph attributes
        graph = normalize_attributes(graph)
        # Class attributes
        self.graph = graph
        self.graph_file_name = file_name
        self.assembly_digraph = None
        self.w_tech = w_tech
        self.w_hand = w_hand
        self.w_tol = w_tol
        self.w_mass = w_mass
        self.w_bal = w_bal
        self.reduction_percentage = reduction_percentage
        self.freedom_matrices = False
        self.dfm_file = dfm_file
        self.pkl_save_format = pkl_save_format
        self.sum_of_sh_path_weights = None
        self.one_assembly_policy = one_assembly_policy
        self.num_par_ass = num_par_ass
        self.num_phases = num_phases
        self.lambda_balance = lambda_balance
        if collision_method not in COLLISION_METHODS:
            raise ValueError(
                f"collision_method must be one of {COLLISION_METHODS}, "
                f"got {collision_method!r}"
            )
        self.collision_method = collision_method

        assert all(
            w >= 0.0 for w in [self.w_tech, self.w_hand, self.w_tol, self.w_mass]
        ), f"All attribute coefficients should be positive\n. w_tech:{self.w_tech}, w_hand:{self.w_hand}, w_tol:{self.w_tol}"
        assert math.isclose(
            self.w_tech + self.w_hand + self.w_tol + self.w_mass, 1.0, abs_tol=1e-3
        ), f"The attribute coefficients should sum to 1\n. w_tech:{self.w_tech}, w_hand:{self.w_hand}, w_tol:{self.w_tol}"

        # Main graph attributes
        self.node_handling = nx.get_node_attributes(graph, "handling")
        self.edge_tolerance = nx.get_edge_attributes(graph, "tolerance")
        self.edge_technology = nx.get_edge_attributes(graph, "technology")
        self.edge_mass = nx.get_edge_attributes(graph, "mass")

        if dfm_file:
            if not isinstance(dfm_file, str):
                raise ValueError(f"DFM file should be a str. {dfm_file} was given.")
            if not dfm_file.endswith(".json"):
                raise ValueError(f"DFM file {dfm_file} should be in JSON format")

            self.freedom_matrices = True
            self.init_dfm_trafo_from_json(dfm_file)
            if collision_method == "directions" and any(
                "free_dirs" not in attr for _, _, attr in self.graph.edges.data()
            ):
                raise ValueError(
                    f"collision_method='directions' needs free directions in the DFM"
                    f" file, which {dfm_file} does not have. Create them with"
                    " pycaalp.freedom_matrices_stl_based.regenerate_dfm_json,"
                    " or pass collision_method='jms' for the check of the JMS"
                    " paper."
                )

        # Set logging mode
        if log_format is None:  # Defaults to INFO
            logger.remove()
            logger.add(sys.stdout, level="INFO")
        elif log_format == "SET_OUT":  # When is already set
            logger.info("Logger was set outside of the Assembly Digraph scope")
        else:
            logger.remove()
            logger.add(sys.stdout, level=log_format)

    def init_dfm_trafo_from_json(self, dfm_filename):
        """Initialize the freedom matrices and the coordinate systems for the given graph."""
        # Read file
        with open(dfm_filename, mode="r", encoding="utf-8") as jf:
            dfm_data_dict = json.load(jf)

        # Assign freedom matrices and coordinate system.
        assign_fm_cs_to_main_graph(main_graph=self.graph, dfm_dict=dfm_data_dict)
        # Add the transformation matrices.
        init_trafo_mats(main_graph=self.graph)

    def calculate_di_edge_weight(
        self,
        new_edge: tuple[int, int],
        layer: int,
        to_node_out_edges_operations: list,
    ) -> float:
        """Calculate the edge weight of the directed edge in the assembly digraph.

        Args:
            new_edge: edge to be added.
            prev_edges: previous edges in the assembly.
            layer: current layer of the assembly digraph.
            temp_graph_edge_tech: current graphs edge weights.

        Returns:
            Calculated edge weight of the assembly digraph.
        """
        edge_weight = 0.0
        # Handling, Tolerance
        max_hand = self.graph[new_edge[0]][new_edge[1]]["handling"]
        max_mass = self.graph[new_edge[0]][new_edge[1]]["mass"]
        edge_tol = self.edge_tolerance.get(new_edge, 0.0)
        # ΝΟΤΕ: This works since each layer adds only one edge
        edge_weight += (
            edge_tol * self.w_tol + max_hand * self.w_hand + max_mass * self.w_mass
        ) / layer

        # Technology
        if len(to_node_out_edges_operations) > 0:
            new_technology = self.edge_technology[new_edge]
            tech_change_count = 0
            for _, _, operation in to_node_out_edges_operations:
                if self.edge_technology[operation] != new_technology:
                    tech_change_count += 1
            tech_change_fraction = tech_change_count / len(to_node_out_edges_operations)
            edge_weight += self.w_tech * tech_change_fraction / layer

        return edge_weight

    def create_assembly_digraph(self) -> nx.DiGraph:
        """
        Computes the assembly digraph of the given graph.
        Fully fused approach: The assembly digraph is computed in place while
        the disassembly states are computed.

        Returns:
            nx.DiGraph: A directed graph representing the assembly states.
        """
        disassembly_states = {0: [list(self.graph.edges())]}
        edges = list(self.graph.edges)
        total_num_layers = self.graph.number_of_edges()
        digraph = nx.DiGraph()

        # Every node stores its state, the joints already assembled, in the node
        # attribute "joints"; the time done at a node is the sum of their times.
        time_weights = nx.get_edge_attributes(self.graph, "time")
        T_total = sum(time_weights.values()) if time_weights else 0.0
        phase_width = T_total / self.num_phases if T_total > 0 else 1.0
        # Add node layer if needed (it is already included on the node name)
        # digraph.add_node(f"{total_num_layers}_1", layer=total_num_layers)

        temp_graph = self.graph.copy()
        # Iterate over the number of layers and remove (num layers + 1) edges from
        # the fully connected graph
        for layer in range(1, total_num_layers + 1):
            disassembly_states[layer] = []
            curr_edge_index = 0

            # Create all combinations of edges to remove
            for comb in itertools.combinations(range(total_num_layers), layer):
                edges_to_remove = [edges[k] for k in comb]
                temp_graph.remove_edges_from(edges_to_remove)

                # Keep only the combinations that satisfy the one assembly policy
                if check_one_assembly_policy(
                    temp_graph, self.one_assembly_policy, self.num_par_ass
                ):
                    disassembly_states[layer].append(list(temp_graph.edges()))
                    curr_edge_index += 1
                    from_joints = frozenset(temp_graph.edges())
                    t_done_from = sum(time_weights.get(e, 0.0) for e in from_joints)

                    # Add connections to the previous layer of the assembly digraph
                    # NOTE: from -> temp_graph, to -> prev_graph(i.e., prev_edges)
                    for prev_edg_index, prev_edges in enumerate(
                        disassembly_states[layer - 1]
                    ):
                        # Skip empty lists, filtered in the previous loop
                        if not prev_edges:
                            continue

                        if set(temp_graph.edges()).issubset(set(prev_edges)):

                            new_edge = (set(prev_edges) - set(temp_graph.edges())).pop()

                            # DFM check
                            if self.freedom_matrices:
                                # NOTE: Check dfm only in new node additions
                                # node addition for a new edge: not edges(partA) OR not edges(partB)
                                # equivalent to not (edges(partA) and edges(partB)) - DM Law
                                if not (
                                    temp_graph.edges(new_edge[0])
                                    and temp_graph.edges(new_edge[1])
                                ):
                                    new_part = (
                                        new_edge[1]
                                        if temp_graph.edges(new_edge[0])
                                        else new_edge[0]
                                    )
                                    if complete_collision_check(
                                        self.graph,
                                        temp_graph,
                                        new_edge,
                                        new_part,
                                        method=self.collision_method,
                                    ):
                                        continue

                            from_name = (
                                str(total_num_layers - layer)
                                + "_"
                                + str(curr_edge_index)
                            )

                            to_name = (
                                str(total_num_layers - layer + 1)
                                + "_"
                                + str(prev_edg_index + 1)
                            )

                            edge_weight = self.calculate_di_edge_weight(
                                new_edge,
                                total_num_layers
                                - layer
                                + 1,  # NOTE: use layer of digraph, not assembly state
                                list(digraph.out_edges(to_name, "operation")),
                            )

                            connected_subgraphs = get_num_connected_subgraphs(
                                temp_graph
                            )
                            # Heuristic to enforce multiple connected subgraphs at first layers
                            # w_conn_subgraphs = (
                            #     1 / (connected_subgraphs**10 + 1) if layer > 2 else 0
                            # )

                            t_done_to = t_done_from + time_weights.get(new_edge, 0.0)

                            phase_before = min(
                                int(t_done_from / phase_width), self.num_phases - 1
                            )
                            phase_after = min(
                                int(t_done_to / phase_width), self.num_phases - 1
                            )
                            if phase_before < phase_after:
                                t_bal_weight = 0  # Need to find range of edge_weights
                            else:
                                t_bal_weight = 1  # Need to find range of edge_weights

                            # time_balanced_weight = (
                            #     self.w_bal * t_bal_weight
                            #     + (1 - self.w_bal) * edge_weight
                            # )
                            time_balanced_weight = t_bal_weight

                            # TODO: try . Principled replacement: for each ideal
                            # boundary b_k = k * phase_width inside
                            # (t_done_from, t_done_to], add the best achievable
                            # cut error
                            #   min(|t_done_from - b_k|, |t_done_to - b_k|)
                            #       / phase_width

                            # if T_total > 0 and self.num_phases > 1:
                            #     from_frac = t_done_from / T_total
                            #     to_frac = t_done_to / T_total
                            #     ideal_fracs = [
                            #         p / self.num_phases
                            #         for p in range(1, self.num_phases)
                            #     ]
                            #     dist_from = min(abs(from_frac - f) for f in ideal_fracs)
                            #     dist_to = min(abs(to_frac - f) for f in ideal_fracs)
                            #     time_balanced_weight = min(dist_from, dist_to)
                            # else:
                            #     time_balanced_weight = edge_weight

                            digraph.add_edge(
                                from_name,
                                to_name,
                                operation=new_edge,
                                edge_weight=edge_weight,
                                connected_subgraphs=connected_subgraphs,
                                # w_conn_subgraphs=w_conn_subgraphs,
                                time_balanced_weight=time_balanced_weight,
                            )
                            digraph.nodes[from_name]["joints"] = from_joints
                            if "joints" not in digraph.nodes[to_name]:
                                # Only the finished assembly is never a "from" node
                                digraph.nodes[to_name]["joints"] = frozenset(prev_edges)

                temp_graph.add_edges_from(edges_to_remove)

            logger.debug(
                f"Finished layer {layer} out of {self.graph.number_of_edges()} "
            )
            logger.debug(f"Number of initial states: {len(disassembly_states[layer])}")

            # Try to remove all the nodes without successor in the current layer of the digraph
            # to avoid checking for them in the next layer
            # Usefull only when dmf
            if self.freedom_matrices:
                num_deleted_nodes = 0
                for i in range(len(disassembly_states[layer])):
                    node_name_to_di_name = (
                        str(total_num_layers - layer) + "_" + str(i + 1)
                    )
                    if node_name_to_di_name not in digraph.nodes:
                        # print(f"Excluding digraph node {node_name_to_di_name}")
                        # Use element since name of digraph nodes starts from 1
                        disassembly_states[layer][i] = None
                        num_deleted_nodes += 1

                logger.debug(
                    f"Deleted nodes: {num_deleted_nodes} out of {len(disassembly_states[layer])}"
                )

        self.assembly_digraph = remove_unreachable_states(digraph)
        return self.assembly_digraph

    def compute_assembly_digraph_complete(self) -> nx.DiGraph:
        """Computes the assembly digraph of the given graph.

        Returns:
            nx.DiGraph: A directed graph representing the assembly digraph.
        """
        # Check if there is no graph
        if self.graph is None:
            raise ValueError("No graph provided")
        start = time.time()
        logger.info("Computing assembly digraph...")
        # Run the complete assembly digraph code.
        self.create_assembly_digraph()

        assert self.assembly_digraph is not None

        # Reduce the graph, protecting the adaptive subgraph's edges (bl-union
        # + diverse re-routing up to 10% of the digraph) so the reduction
        # cannot destroy the near-optimal paths
        if self.reduction_percentage:
            protected_edges = find_adaptive_protected_edges(
                self, lam=self.lambda_balance
            )
            self.assembly_digraph = filter_assembly_digraph_edges(
                self.assembly_digraph,
                self.reduction_percentage,
                self.get_num_layers,
                protected_edges,
            )

        # Independent calculation, i.e., run shortest path again
        self.sum_of_sh_path_weights = calculate_sum_of_sh_path_weights(self)

        stop_comp_cuts_ev = time.time() - start
        # Log the total time
        logger.debug(f"Time to compute assembly digraph: {stop_comp_cuts_ev} sec")
        return self.assembly_digraph

    def set_blended_weights(self, lam, out_attr="blended_weight"):
        """Set the per-edge blended enumeration weight for the given λ.

        Writes w_blend = (1-λ)·edge_weight_norm + λ·misalignment_norm onto every
        edge of the assembly digraph (see pycaalp.gapp.paths.set_blended_weights).
        One call serves any k; re-call with a different λ to re-blend without
        rebuilding the (expensive) digraph. Returns the assembly digraph.
        """
        time_weights = nx.get_edge_attributes(self.graph, "time")
        return _set_blended(
            self.assembly_digraph, time_weights, self.num_phases, lam, out_attr
        )

    def save_class_to_pickle(self, file_name: str = "assembly_digraph.pkl") -> None:
        """Saves the AssemblyDigraph class to a pickle file by converting it to a dictionary.

        Args:
            file_name: File name of the PKL output to be generated.
        """
        if self.pkl_save_format == "dict":
            graph_to_dict = assembly_digraph_to_dict(self)
            save_to_pkl(graph_to_dict, file_name=file_name)
        elif self.pkl_save_format == "class":
            save_to_pkl(self, file_name=file_name)
        else:
            raise ValueError("Unknown pickle save format")
        logger.info(f"Saved assembly digraph class to pickle file {file_name}")

    def generate_assembly_digraph_file_complete(
        self, file_name="assembly_digraph.pkl"
    ) -> None:
        """Generates an assembly digraph file by computing the assembly digraph
        and saving the assembly digraph class to a pickle file.

        Args:
            file_name: File name of the PKL output to be generated.
        """
        if self.freedom_matrices:
            print(
                f"Generating assembly digraph file from {self.graph_file_name}"
                "using freedom matrices"
            )
        else:
            print(
                f"Generating assembly digraph file from {self.graph_file_name}"
                " (no freedom matrices)"
            )
        self.compute_assembly_digraph_complete()
        self.save_class_to_pickle(file_name=file_name)

    def get_init_graph(self) -> nx.Graph:
        """Get the main assembly graph"""
        return self.graph

    def get_num_simple_paths(self) -> int:
        """Get the number of the simple paths of an assembly digraph"""
        if not self.assembly_digraph:
            raise ValueError("No assembly digraph exist.")
        return calculate_num_simple_paths(self)

    @property
    def get_num_layers(self) -> int:
        """Get the number of layers of a assembly digraph"""
        # NOTE: compute indirectly the number of layers but efficient
        if not self.assembly_digraph:
            raise ValueError("No assembly digraph exists")
        return self.graph.number_of_edges() + 1
