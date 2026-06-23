use super::{Tool, ToolDef};
use serde::Deserialize;
use std::io::{BufRead, BufReader};

pub struct GrepTool;

#[derive(Deserialize)]
struct Args {
    pattern: String,
    path: Option<String>,
    glob: Option<String>,
}

#[async_trait::async_trait]
impl ToolDef for GrepTool {
    fn definition(&self) -> Tool {
        Tool {
            name: "Grep".into(),
            description: "Search file contents with regex. Returns file:line:content matches."
                .into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regex pattern to search for" },
                    "path": { "type": "string", "description": "Directory to search (defaults to cwd)" },
                    "glob": { "type": "string", "description": "File glob filter (e.g. '*.rs')" }
                },
                "required": ["pattern"]
            }),
        }
    }

    fn supports_parallel(&self) -> bool {
        true
    }

    async fn execute(&self, arguments: &str) -> String {
        let args: Args = match serde_json::from_str(arguments) {
            Ok(a) => a,
            Err(e) => return format!("Invalid arguments: {e}"),
        };
        let re = match regex::Regex::new(&args.pattern) {
            Ok(r) => r,
            Err(e) => return format!("Invalid regex: {e}"),
        };
        let base = args.path.as_deref().unwrap_or(".");
        let matches = search_files(&re, base, args.glob.as_deref());
        if matches.is_empty() {
            "No matches found".into()
        } else {
            matches.join("\n")
        }
    }
}

fn search_files(re: &regex::Regex, base: &str, glob_pattern: Option<&str>) -> Vec<String> {
    let mut matches = Vec::new();
    for entry in walkdir::WalkDir::new(base)
        .into_iter()
        .filter_entry(|e| !is_hidden(e))
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if !matches_glob_filter(path, glob_pattern) {
            continue;
        }
        search_file(re, path, &mut matches);
        if matches.len() >= 50 {
            break;
        }
    }
    matches
}

fn matches_glob_filter(path: &std::path::Path, glob_pattern: Option<&str>) -> bool {
    let Some(glob_pat) = glob_pattern else {
        return true;
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    glob_to_regex(glob_pat).is_match(name)
}

fn search_file(re: &regex::Regex, path: &std::path::Path, matches: &mut Vec<String>) {
    let Ok(file) = std::fs::File::open(path) else {
        return;
    };
    let reader = BufReader::new(file);
    for (i, line) in reader.lines().enumerate() {
        if let Ok(line) = line {
            if re.is_match(&line) {
                matches.push(format!("{}:{}:{}", path.display(), i + 1, line));
                if matches.len() >= 50 {
                    return;
                }
            }
        }
    }
}

fn is_hidden(entry: &walkdir::DirEntry) -> bool {
    entry.file_name().to_str().is_some_and(|s| {
        s.starts_with('.') || s == "node_modules" || s == "target" || s == "vendor"
    })
}

fn glob_to_regex(pattern: &str) -> regex::Regex {
    let escaped = regex::escape(pattern)
        .replace(r"\*", ".*")
        .replace(r"\?", ".");
    regex::Regex::new(&format!("^{escaped}$")).unwrap_or_else(|_| regex::Regex::new(".*").unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "llm-sdk-grep-test-{}-{nanos}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();

            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_file(base: &Path, relative_path: &str, content: &str) {
        let path = base.join(relative_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }

    #[test]
    fn glob_to_regex_matches_star_and_question() {
        let regex = glob_to_regex("file-?.*.rs");

        assert!(regex.is_match("file-a.test.rs"));
        assert!(!regex.is_match("file-ab.test.rs"));
        assert!(!regex.is_match("other-a.test.rs"));
    }

    #[test]
    fn matches_glob_filter_allows_missing_filter() {
        assert!(matches_glob_filter(Path::new("notes.txt"), None));
    }

    #[test]
    fn matches_glob_filter_checks_file_name_only() {
        assert!(matches_glob_filter(Path::new("src/main.rs"), Some("*.rs")));
        assert!(!matches_glob_filter(
            Path::new("src/main.txt"),
            Some("*.rs")
        ));
    }

    #[tokio::test]
    async fn execute_rejects_invalid_arguments() {
        let output = GrepTool.execute("not json").await;

        assert!(output.starts_with("Invalid arguments:"));
    }

    #[tokio::test]
    async fn execute_rejects_invalid_regex() {
        let output = GrepTool.execute(r#"{"pattern":"["}"#).await;

        assert!(output.starts_with("Invalid regex:"));
    }

    #[tokio::test]
    async fn execute_reports_no_matches() {
        let dir = TestDir::new();
        write_file(dir.path(), "notes.txt", "alpha\nbeta\n");

        let output = GrepTool
            .execute(&format!(
                r#"{{"pattern":"gamma","path":{}}}"#,
                serde_json::to_string(dir.path().to_str().unwrap()).unwrap()
            ))
            .await;

        assert_eq!(output, "No matches found");
    }

    #[test]
    fn search_files_returns_file_line_and_content_matches() {
        let dir = TestDir::new();
        write_file(
            dir.path(),
            "notes.txt",
            "alpha\nbeta target\ngamma target\n",
        );
        let regex = regex::Regex::new("target").unwrap();

        let matches = search_files(&regex, dir.path().to_str().unwrap(), None);

        assert_eq!(matches.len(), 2);
        assert!(matches[0].ends_with("notes.txt:2:beta target"));
        assert!(matches[1].ends_with("notes.txt:3:gamma target"));
    }

    #[test]
    fn search_files_applies_glob_filter() {
        let dir = TestDir::new();
        write_file(dir.path(), "notes.txt", "target\n");
        write_file(dir.path(), "main.rs", "target\n");
        let regex = regex::Regex::new("target").unwrap();

        let matches = search_files(&regex, dir.path().to_str().unwrap(), Some("*.rs"));

        assert_eq!(matches.len(), 1);
        assert!(matches[0].ends_with("main.rs:1:target"));
    }

    #[test]
    fn search_files_skips_hidden_and_dependency_dirs() {
        let dir = TestDir::new();
        write_file(dir.path(), ".hidden.txt", "target\n");
        write_file(dir.path(), "node_modules/pkg/file.txt", "target\n");
        write_file(dir.path(), "target/debug/file.txt", "target\n");
        write_file(dir.path(), "vendor/lib/file.txt", "target\n");
        write_file(dir.path(), "visible.txt", "target\n");
        let regex = regex::Regex::new("target").unwrap();

        let matches = search_files(&regex, dir.path().to_str().unwrap(), None);

        assert_eq!(matches.len(), 1);
        assert!(matches[0].ends_with("visible.txt:1:target"));
    }

    #[test]
    fn search_files_stops_after_fifty_matches() {
        let dir = TestDir::new();
        for index in 0..75 {
            write_file(dir.path(), &format!("file-{index:02}.txt"), "target\n");
        }
        let regex = regex::Regex::new("target").unwrap();

        let matches = search_files(&regex, dir.path().to_str().unwrap(), None);

        assert_eq!(matches.len(), 50);
    }
}
