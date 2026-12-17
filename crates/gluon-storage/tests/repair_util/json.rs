//! A small JSON checker (no new dependency), copied from
//! `tests/verify_fsck.rs`: parses one value, for `gluon-fsck --repair
//! --json` and `RepairReport::to_json`.

/// A JSON value, as far as the tests need it.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Every string in the value, keys included.
    pub fn strings(&self, out: &mut Vec<String>) {
        match self {
            Json::Str(s) => out.push(s.clone()),
            Json::Arr(v) => v.iter().for_each(|x| x.strings(out)),
            Json::Obj(v) => {
                for (k, x) in v {
                    out.push(k.clone());
                    x.strings(out);
                }
            }
            _ => {}
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", c as char, self.at))
        }
    }

    fn lit(&mut self, s: &str, v: Json) -> Result<Json, String> {
        if self.b[self.at..].starts_with(s.as_bytes()) {
            self.at += s.len();
            Ok(v)
        } else {
            Err(format!("bad literal at {}", self.at))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Obj(v));
                }
                loop {
                    self.ws();
                    let k = match self.value()? {
                        Json::Str(s) => s,
                        x => return Err(format!("object key {x:?} is not a string")),
                    };
                    self.eat(b':')?;
                    let x = self.value()?;
                    v.push((k, x));
                    self.ws();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Obj(v));
                        }
                        _ => return Err(format!("expected , or }} at {}", self.at)),
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Arr(v));
                }
                loop {
                    v.push(self.value()?);
                    self.ws();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Arr(v));
                        }
                        _ => return Err(format!("expected , or ] at {}", self.at)),
                    }
                }
            }
            Some(b'"') => {
                self.at += 1;
                let mut s = Vec::new();
                loop {
                    let c = *self.b.get(self.at).ok_or("unterminated string")?;
                    self.at += 1;
                    match c {
                        b'"' => break,
                        b'\\' => {
                            let e = *self.b.get(self.at).ok_or("unterminated escape")?;
                            self.at += 1;
                            match e {
                                b'"' | b'\\' | b'/' => s.push(e),
                                b'b' => s.push(8),
                                b'f' => s.push(12),
                                b'n' => s.push(b'\n'),
                                b'r' => s.push(b'\r'),
                                b't' => s.push(b'\t'),
                                b'u' => {
                                    let h = self.b.get(self.at..self.at + 4).ok_or("short \\u")?;
                                    let h = std::str::from_utf8(h).map_err(|e| e.to_string())?;
                                    let cp =
                                        u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                                    self.at += 4;
                                    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                                    s.extend_from_slice(ch.to_string().as_bytes());
                                }
                                _ => return Err(format!("bad escape at {}", self.at)),
                            }
                        }
                        0..=0x1F => return Err(format!("control byte in a string at {}", self.at)),
                        _ => s.push(c),
                    }
                }
                String::from_utf8(s)
                    .map(Json::Str)
                    .map_err(|e| e.to_string())
            }
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'n') => self.lit("null", Json::Null),
            Some(c) if *c == b'-' || c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.b.len()
                    && matches!(
                        self.b[self.at],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.at += 1;
                }
                let t = std::str::from_utf8(&self.b[start..self.at]).map_err(|e| e.to_string())?;
                t.parse::<f64>()
                    .map(Json::Num)
                    .map_err(|e| format!("bad number {t:?}: {e}"))
            }
            other => Err(format!("unexpected {other:?} at {}", self.at)),
        }
    }
}

/// Parses `s` as exactly one JSON value.
pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: s.as_bytes(),
        at: 0,
    };
    let v = p.value()?;
    p.ws();
    if p.at != p.b.len() {
        return Err(format!("trailing bytes at {}", p.at));
    }
    Ok(v)
}

impl Json {
    /// The value of `key` in an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(k, _)| k == key).map(|(_, x)| x),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_num(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }
}

/// The checker's own test (run by `tests/repair_fsck.rs`).
pub fn self_test() {
    let v = parse_json(r#" {"a": [1, -2.5e3, true, false, null, "x\"\u00e9"], "b": {}} "#).unwrap();
    let mut s = Vec::new();
    v.strings(&mut s);
    assert_eq!(s, vec!["a", "x\"é", "b"]);
    assert_eq!(v.get("b"), Some(&Json::Obj(Vec::new())));
    for bad in ["", "{", "{} {}", "{a:1}", "[1,]", "\"\n\""] {
        assert!(parse_json(bad).is_err(), "{bad:?} parsed");
    }
}
