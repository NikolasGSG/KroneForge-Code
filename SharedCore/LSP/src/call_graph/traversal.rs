use crate::ecpg::{EcpgEdgeKind, EcpgNodeKind, ExtendedCodePropertyGraph};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallGraphNeighbor {
    pub symbol_name: String,
    pub node_id: u64,
    pub kind: String,
    pub document_uri: String,
    pub line_number: usize,
    pub hop_distance: usize,
    pub signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallGraphNeighborhood {
    pub root_symbol: String,
    pub incoming_callers: Vec<CallGraphNeighbor>,
    pub outgoing_callees: Vec<CallGraphNeighbor>,
    pub related_type_signatures: Vec<String>,
    pub total_nodes: usize,
}

pub struct CallGraphTraversalEngine {
    graph: ExtendedCodePropertyGraph,
    uri_by_node_id: HashMap<u64, String>,
}

impl CallGraphTraversalEngine {
    pub fn new(graph: ExtendedCodePropertyGraph, uri_by_node_id: HashMap<u64, String>) -> Self {
        Self {
            graph,
            uri_by_node_id,
        }
    }

    pub fn find_node_by_symbol(&self, symbol_name: &str) -> Option<u64> {
        let clean = symbol_name.trim();
        for (id, node) in &self.graph.nodes {
            if node.label.contains(clean) {
                return Some(*id);
            }
        }
        None
    }

    pub fn find_incoming_callers(&self, root_node_id: u64, max_depth: usize) -> Vec<CallGraphNeighbor> {
        let mut results = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        visited.insert(root_node_id);
        queue.push_back((root_node_id, 0usize));

        while let Some((curr_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            if let Some(incoming_edges) = self.graph.incoming.get(&curr_id) {
                for edge in incoming_edges {
                    if edge.kind == EcpgEdgeKind::CallGraph || edge.kind == EcpgEdgeKind::ControlFlow {
                        if !visited.contains(&edge.from) {
                            visited.insert(edge.from);
                            let neighbor_depth = depth + 1;

                            if let Some(caller_node) = self.graph.nodes.get(&edge.from) {
                                let doc_uri = self
                                    .uri_by_node_id
                                    .get(&edge.from)
                                    .cloned()
                                    .unwrap_or_else(|| "unknown".to_string());

                                results.push(CallGraphNeighbor {
                                    symbol_name: caller_node.label.clone(),
                                    node_id: caller_node.id,
                                    kind: format!("{:?}", caller_node.kind),
                                    document_uri: doc_uri,
                                    line_number: caller_node.start_line,
                                    hop_distance: neighbor_depth,
                                    signature: Some(caller_node.label.clone()),
                                });

                                queue.push_back((edge.from, neighbor_depth));
                            }
                        }
                    }
                }
            }
        }

        results
    }

    pub fn find_outgoing_callees(&self, root_node_id: u64, max_depth: usize) -> Vec<CallGraphNeighbor> {
        let mut results = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        visited.insert(root_node_id);
        queue.push_back((root_node_id, 0usize));

        while let Some((curr_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            if let Some(outgoing_edges) = self.graph.outgoing.get(&curr_id) {
                for edge in outgoing_edges {
                    if edge.kind == EcpgEdgeKind::CallGraph || edge.kind == EcpgEdgeKind::ControlFlow {
                        if !visited.contains(&edge.to) {
                            visited.insert(edge.to);
                            let neighbor_depth = depth + 1;

                            if let Some(callee_node) = self.graph.nodes.get(&edge.to) {
                                let doc_uri = self
                                    .uri_by_node_id
                                    .get(&edge.to)
                                    .cloned()
                                    .unwrap_or_else(|| "unknown".to_string());

                                results.push(CallGraphNeighbor {
                                    symbol_name: callee_node.label.clone(),
                                    node_id: callee_node.id,
                                    kind: format!("{:?}", callee_node.kind),
                                    document_uri: doc_uri,
                                    line_number: callee_node.start_line,
                                    hop_distance: neighbor_depth,
                                    signature: Some(callee_node.label.clone()),
                                });

                                queue.push_back((edge.to, neighbor_depth));
                            }
                        }
                    }
                }
            }
        }

        results
    }

    pub fn resolve_type_signatures(&self, symbol_name: &str) -> Vec<String> {
        let mut signatures = Vec::new();
        let clean = symbol_name.trim();

        for node in self.graph.nodes.values() {
            if (node.kind == EcpgNodeKind::ClassDeclaration
                || node.kind == EcpgNodeKind::FunctionDeclaration)
                && node.label.contains(clean)
            {
                signatures.push(format!("Signature: {}", node.label));
            }
        }

        signatures
    }

    pub fn assemble_call_graph_neighborhood(
        &self,
        symbol_name: &str,
        radius: usize,
    ) -> Result<CallGraphNeighborhood, String> {
        let root_id = self
            .find_node_by_symbol(symbol_name)
            .ok_or_else(|| format!("Symbol '{}' not located in graph", symbol_name))?;

        let incoming_callers = self.find_incoming_callers(root_id, radius);
        let outgoing_callees = self.find_outgoing_callees(root_id, radius);
        let related_type_signatures = self.resolve_type_signatures(symbol_name);

        let total_nodes = 1 + incoming_callers.len() + outgoing_callees.len();

        Ok(CallGraphNeighborhood {
            root_symbol: symbol_name.to_string(),
            incoming_callers,
            outgoing_callees,
            related_type_signatures,
            total_nodes,
        })
    }
}
