mod bash;
mod glob;
mod grep;
mod read;
mod write;

use std::sync::Arc;

/// Definition sent to the API.
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// A tool call returned by the model.
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Trait each tool implements — definition + execution.
#[async_trait::async_trait]
pub trait ToolDef: Send + Sync {
    fn definition(&self) -> Tool;
    async fn execute(&self, arguments: &str) -> String;

    /// Whether this tool can run in parallel with other parallel-safe tools.
    /// Default: false (serial execution).
    fn supports_parallel(&self) -> bool {
        false
    }
}

/// Registry of tools.
pub struct ToolSet {
    tools: Vec<Arc<dyn ToolDef>>,
}

impl ToolSet {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn with_tool(mut self, tool: impl ToolDef + 'static) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Standard set: Read + Write + Glob + Grep + Bash.
    pub fn standard() -> Self {
        Self::new()
            .with_tool(read::ReadTool)
            .with_tool(write::WriteTool)
            .with_tool(glob::GlobTool)
            .with_tool(grep::GrepTool)
            .with_tool(bash::BashTool::new())
    }

    /// Standard set with Bash working directory set.
    pub fn standard_with_cwd(cwd: impl Into<std::path::PathBuf>) -> Self {
        Self::new()
            .with_tool(read::ReadTool)
            .with_tool(write::WriteTool)
            .with_tool(glob::GlobTool)
            .with_tool(grep::GrepTool)
            .with_tool(bash::BashTool::new().with_working_dir(cwd))
    }

    /// Standard set with Bash sandboxed via a command prefix (e.g. bwrap).
    pub fn standard_sandboxed(command_prefix: Vec<String>) -> Self {
        Self::new()
            .with_tool(read::ReadTool)
            .with_tool(write::WriteTool)
            .with_tool(glob::GlobTool)
            .with_tool(grep::GrepTool)
            .with_tool(bash::BashTool::new().with_command_prefix(command_prefix))
    }

    pub fn definitions(&self) -> Vec<Tool> {
        self.tools.iter().map(|t| t.definition()).collect()
    }

    pub async fn execute(&self, call: &ToolCall) -> String {
        for tool in &self.tools {
            let def = tool.definition();
            if def.name == call.name {
                return tool.execute(&call.arguments).await;
            }
        }
        format!("Unknown tool: {}", call.name)
    }

    /// Merge another ToolSet into this one (consumes both).
    pub fn merge(mut self, other: ToolSet) -> Self {
        self.tools.extend(other.tools);
        self
    }

    pub fn supports_parallel(&self, tool_name: &str) -> bool {
        self.tools
            .iter()
            .find(|t| t.definition().name == tool_name)
            .is_some_and(|t| t.supports_parallel())
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

impl Default for ToolSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_names(set: &ToolSet) -> Vec<String> {
        set.definitions().iter().map(|d| d.name.clone()).collect()
    }

    #[test]
    fn standard_has_five_tools() {
        let names = tool_names(&ToolSet::standard());
        assert_eq!(names, vec!["Read", "Write", "Glob", "Grep", "Bash"]);
    }

    #[test]
    fn standard_sandboxed_has_same_tools() {
        let names = tool_names(&ToolSet::standard_sandboxed(vec![
            "bwrap".into(),
            "--".into(),
        ]));
        assert_eq!(names, vec!["Read", "Write", "Glob", "Grep", "Bash"]);
    }

    #[tokio::test]
    async fn sandboxed_bash_uses_prefix() {
        // "env --" is a transparent wrapper that proves the prefix is wired through
        let set = ToolSet::standard_sandboxed(vec!["env".into(), "--".into()]);
        let call = ToolCall {
            id: "1".into(),
            name: "Bash".into(),
            arguments: r#"{"command": "echo works"}"#.into(),
        };
        let result = set.execute(&call).await;
        assert_eq!(result.trim(), "works");
    }

    #[tokio::test]
    async fn execute_reports_unknown_tool() {
        let set = ToolSet::standard();
        let call = ToolCall {
            id: "missing".into(),
            name: "Nope".into(),
            arguments: "{}".into(),
        };

        let result = set.execute(&call).await;

        assert_eq!(result, "Unknown tool: Nope");
    }

    #[test]
    fn merge_and_empty_track_registered_tools() {
        let merged = ToolSet::new().merge(ToolSet::standard_with_cwd("."));

        assert!(!merged.is_empty());
        assert_eq!(
            tool_names(&merged),
            vec!["Read", "Write", "Glob", "Grep", "Bash"]
        );
    }

    #[test]
    fn supports_parallel_uses_tool_definition() {
        let set = ToolSet::standard();

        assert!(set.supports_parallel("Read"));
        assert!(set.supports_parallel("Glob"));
        assert!(!set.supports_parallel("Write"));
        assert!(!set.supports_parallel("Missing"));
    }

    #[tokio::test]
    async fn read_tool_reads_limited_numbered_lines() {
        let dir = std::env::temp_dir().join("llm-sdk-read-tool-test");
        let file = dir.join("sample.txt");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&file, "one\ntwo\nthree\n").unwrap();
        let set = ToolSet::standard();
        let call = ToolCall {
            id: "read".into(),
            name: "Read".into(),
            arguments: serde_json::json!({
                "file_path": file,
                "offset": 2,
                "limit": 1
            })
            .to_string(),
        };

        let result = set.execute(&call).await;

        assert_eq!(result, "     2\ttwo\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn write_tool_creates_parent_directories() {
        let dir = std::env::temp_dir().join("llm-sdk-write-tool-test");
        let file = dir.join("nested/out.txt");
        let _ = std::fs::remove_dir_all(&dir);
        let set = ToolSet::standard();
        let call = ToolCall {
            id: "write".into(),
            name: "Write".into(),
            arguments: serde_json::json!({
                "file_path": file,
                "content": "hello"
            })
            .to_string(),
        };

        let result = set.execute(&call).await;

        assert!(result.contains("Wrote 5 bytes"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "hello");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn glob_tool_finds_matching_files_from_base_path() {
        let dir = std::env::temp_dir().join("llm-sdk-glob-tool-test");
        let src = dir.join("src");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("lib.rs"), "").unwrap();
        std::fs::write(src.join("readme.md"), "").unwrap();
        let set = ToolSet::standard();
        let call = ToolCall {
            id: "glob".into(),
            name: "Glob".into(),
            arguments: serde_json::json!({
                "pattern": "*.rs",
                "path": src
            })
            .to_string(),
        };

        let result = set.execute(&call).await;

        assert!(result.ends_with("lib.rs"));
        assert!(!result.contains("readme.md"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
