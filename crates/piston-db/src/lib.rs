mod db;
mod error;
mod models;

pub use db::Database;
pub use error::{DbError, DbResult};
pub use models::{ModelParams, ModelPatch, ModelRecord, NewModel, UserRecord};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn crud_models_roundtrip() {
        let db = Database::open_in_memory().expect("open in-memory db");
        assert!(db.list_models().unwrap().is_empty());

        let created = db
            .add_model(NewModel {
                alias: "phi4".to_string(),
                gguf_path: PathBuf::from("/models/Phi-4-mini.gguf"),
                system_prompt: Some("You are concise.".to_string()),
                params: ModelParams {
                    temperature: Some(0.3),
                    threads: Some(6),
                    ..Default::default()
                },
            })
            .expect("insert phi4");

        assert_eq!(created.alias, "phi4");
        assert_eq!(created.gguf_path, PathBuf::from("/models/Phi-4-mini.gguf"));
        assert_eq!(created.system_prompt.as_deref(), Some("You are concise."));
        assert_eq!(created.params.temperature, Some(0.3));
        assert_eq!(created.params.threads, Some(6));

        let fetched = db.get_model("phi4").unwrap().expect("phi4 exists");
        assert_eq!(fetched, created);

        let updated = db
            .update_model(
                "phi4",
                ModelPatch {
                    new_alias: Some("phi4-fast".to_string()),
                    system_prompt: Some(None),
                    params: Some(ModelParams {
                        temperature: Some(0.0),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .expect("update model");
        assert_eq!(updated.alias, "phi4-fast");
        assert_eq!(updated.system_prompt, None);
        assert_eq!(updated.params.temperature, Some(0.0));
        assert!(db.get_model("phi4").unwrap().is_none());

        let list = db.list_models().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].alias, "phi4-fast");

        let removed = db.remove_model("phi4-fast").unwrap();
        assert_eq!(removed.id, updated.id);
        assert!(db.list_models().unwrap().is_empty());
    }

    #[test]
    fn rejects_duplicate_and_empty_aliases() {
        let db = Database::open_in_memory().unwrap();
        let err = db
            .add_model(NewModel {
                alias: "   ".to_string(),
                gguf_path: PathBuf::from("/models/a.gguf"),
                system_prompt: None,
                params: ModelParams::default(),
            })
            .unwrap_err();
        assert!(matches!(err, DbError::InvalidAlias(_)));

        db.add_model(NewModel {
            alias: "qwen".to_string(),
            gguf_path: PathBuf::from("/models/qwen.gguf"),
            system_prompt: None,
            params: ModelParams::default(),
        })
        .unwrap();

        let dup = db
            .add_model(NewModel {
                alias: "qwen".to_string(),
                gguf_path: PathBuf::from("/models/qwen2.gguf"),
                system_prompt: None,
                params: ModelParams::default(),
            })
            .unwrap_err();
        assert!(matches!(dup, DbError::DuplicateAlias(a) if a == "qwen"));
    }

    #[test]
    fn creates_and_fetches_users() {
        let db = Database::open_in_memory().unwrap();
        let user = db
            .create_user("alice", "scrypt$hash", "admin")
            .expect("create user");
        assert_eq!(user.username, "alice");
        assert_eq!(user.role, "admin");
        assert_eq!(db.get_user("alice").unwrap(), Some(user));

        let dup = db.create_user("alice", "other", "user").unwrap_err();
        assert!(matches!(dup, DbError::DuplicateUser(u) if u == "alice"));
    }

    #[test]
    fn opens_on_disk_and_persists_across_reopen() {
        let tmp = std::env::temp_dir().join(format!("piston_db_test_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        {
            let db = Database::open(&tmp).expect("open disk db");
            db.add_model(NewModel {
                alias: "local".to_string(),
                gguf_path: PathBuf::from("/tmp/local.gguf"),
                system_prompt: None,
                params: ModelParams::default(),
            })
            .unwrap();
        }

        {
            let db = Database::open(&tmp).expect("reopen disk db");
            let found = db.get_model("local").unwrap().expect("persisted model");
            assert_eq!(found.gguf_path, PathBuf::from("/tmp/local.gguf"));
        }

        let _ = std::fs::remove_file(&tmp);
    }
}
