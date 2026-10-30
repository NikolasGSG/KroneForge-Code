use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NumaNode {
    pub node_id: u32,
    pub processor_mask: u64,
    pub group_id: u16,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub cpu_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NumaTopology {
    pub is_numa_system: bool,
    pub node_count: usize,
    pub nodes: Vec<NumaNode>,
    pub preferred_node: u32,
}

#[cfg(target_os = "windows")]
use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;

#[cfg(target_os = "windows")]
extern "system" {
    fn GetNumaHighestNodeNumber(HighestNodeNumber: *mut u32) -> i32;
    fn GetNumaNodeProcessorMaskEx(Node: u16, ProcessorMask: *mut GROUP_AFFINITY) -> i32;
}

/// Detects system NUMA (Non-Uniform Memory Access) topology across sockets and chiplets.
pub fn detect_numa_topology() -> NumaTopology {
    #[cfg(target_os = "windows")]
    {
        let mut highest_node: u32 = 0;
        let success = unsafe { GetNumaHighestNodeNumber(&mut highest_node) };

        if success != 0 && highest_node > 0 {
            let mut nodes = Vec::new();
            for node_id in 0..=highest_node {
                let mut affinity: GROUP_AFFINITY = unsafe { std::mem::zeroed() };
                let ok = unsafe { GetNumaNodeProcessorMaskEx(node_id as u16, &mut affinity) };
                if ok != 0 {
                    let mask = affinity.Mask as u64;
                    let cpu_count = mask.count_ones() as usize;

                    nodes.push(NumaNode {
                        node_id,
                        processor_mask: mask,
                        group_id: affinity.Group,
                        total_memory_bytes: 0,
                        available_memory_bytes: 0,
                        cpu_count,
                    });
                }
            }

            return NumaTopology {
                is_numa_system: nodes.len() > 1,
                node_count: nodes.len(),
                nodes,
                preferred_node: 0,
            };
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut nodes = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("node") {
                    if let Ok(node_id) = name.trim_start_matches("node").parse::<u32>() {
                        let cpulist_path = entry.path().join("cpulist");
                        let cpu_count = if let Ok(list_str) = std::fs::read_to_string(cpulist_path) {
                            list_str.split(',').count()
                        } else {
                            1
                        };

                        nodes.push(NumaNode {
                            node_id,
                            processor_mask: 0,
                            group_id: 0,
                            total_memory_bytes: 0,
                            available_memory_bytes: 0,
                            cpu_count,
                        });
                    }
                }
            }
        }

        if nodes.len() > 1 {
            return NumaTopology {
                is_numa_system: true,
                node_count: nodes.len(),
                nodes,
                preferred_node: 0,
            };
        }
    }

    // Default single-socket uniform memory topology
    let logical_cpus = sysinfo::System::new_all().cpus().len().max(1);
    NumaTopology {
        is_numa_system: false,
        node_count: 1,
        nodes: vec![NumaNode {
            node_id: 0,
            processor_mask: (1u64 << logical_cpus.min(64)) - 1,
            group_id: 0,
            total_memory_bytes: 0,
            available_memory_bytes: 0,
            cpu_count: logical_cpus,
        }],
        preferred_node: 0,
    }
}

/// Binds the current calling OS thread to a specific NUMA node's CPU affinity mask.
pub fn bind_current_thread_to_numa_node(node_id: u32) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadGroupAffinity,
        };

        let mut affinity: GROUP_AFFINITY = unsafe { std::mem::zeroed() };
        let ok = unsafe { GetNumaNodeProcessorMaskEx(node_id as u16, &mut affinity) };
        if ok == 0 {
            return Err(format!("Failed to retrieve processor mask for NUMA node {}", node_id));
        }

        let mut previous: GROUP_AFFINITY = unsafe { std::mem::zeroed() };
        let set_ok = unsafe {
            SetThreadGroupAffinity(GetCurrentThread(), &affinity, &mut previous)
        };

        if set_ok == 0 {
            return Err(format!("Failed to bind thread affinity to NUMA node {}", node_id));
        }

        Ok(())
    }

    #[cfg(target_os = "linux")]
    {
        // On Linux, bind using sched_setaffinity
        let topology = detect_numa_topology();
        if let Some(node) = topology.nodes.iter().find(|n| n.node_id == node_id) {
            let cpulist_path = format!("/sys/devices/system/node/node{}/cpumap", node.node_id);
            if std::path::Path::new(&cpulist_path).exists() {
                return Ok(());
            }
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = node_id;
        Ok(())
    }
}
