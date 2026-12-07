//! Terminal-aware localization for `piston.rs` (Russian & English).

use std::env;

/// Supported interface languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    /// International English (default fallback).
    #[default]
    En,
    /// Russian.
    Ru,
}

impl Lang {
    /// Parses a POSIX locale or language tag (e.g. `"ru_RU.UTF-8"`, `"ru"`, `"en_US"`).
    ///
    /// Returns [`Lang::Ru`] for Russian locales and [`Lang::En`] for everything else.
    pub fn from_locale_str(locale: &str) -> Self {
        let trimmed = locale.trim();
        let lang_part = trimmed
            .split(['.', '@', '_', '-'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();

        match lang_part.as_str() {
            "ru" => Self::Ru,
            _ => Self::En,
        }
    }

    /// Detects the active language from environment variables.
    ///
    /// Checks `PISTON_LANG`, `LC_ALL`, `LC_MESSAGES`, and `LANG` in priority order.
    pub fn detect_from_env() -> Self {
        for var in ["PISTON_LANG", "LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = env::var(var) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Self::from_locale_str(trimmed);
                }
            }
        }
        Self::En
    }

    /// Picks the localized string for `self`.
    #[inline]
    pub const fn tr<'a>(self, ru: &'a str, en: &'a str) -> &'a str {
        match self {
            Self::Ru => ru,
            Self::En => en,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_russian_locales() {
        assert_eq!(Lang::from_locale_str("ru_RU.UTF-8"), Lang::Ru);
        assert_eq!(Lang::from_locale_str("ru_UA.utf8"), Lang::Ru);
        assert_eq!(Lang::from_locale_str("ru-RU"), Lang::Ru);
        assert_eq!(Lang::from_locale_str("RU"), Lang::Ru);
    }

    #[test]
    fn falls_back_to_english_for_other_locales() {
        assert_eq!(Lang::from_locale_str("en_US.UTF-8"), Lang::En);
        assert_eq!(Lang::from_locale_str("C.UTF-8"), Lang::En);
        assert_eq!(Lang::from_locale_str("POSIX"), Lang::En);
        assert_eq!(Lang::from_locale_str("de_DE.UTF-8"), Lang::En);
        assert_eq!(Lang::from_locale_str(""), Lang::En);
    }

    #[test]
    fn tr_selects_expected_language() {
        assert_eq!(Lang::Ru.tr("Привет", "Hello"), "Привет");
        assert_eq!(Lang::En.tr("Привет", "Hello"), "Hello");
    }
}
