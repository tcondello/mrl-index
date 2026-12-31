# Parser fuzzing

Stable mutation and property tests run with:

```sh
cargo test --release --test test_parser_fuzz
```

For coverage-guided fuzzing, install `cargo-fuzz` and run:

```sh
cargo +nightly fuzz run metadata
cargo +nightly fuzz run ivf
```
