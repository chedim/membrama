# membrama
Graphlink + reactor + llama.cpp + membrane memory injector.

A GraphLink peer (protocol v2 only, graphlink 0.4.0): `membrama serve --peer <name> --ns <namespace> --model <gguf> --n-ctx <n> --val-cap <n> --bank-cap <bytes> --queue-bytes <bytes> --window <n> --stall-s <seconds> --reassembly-bytes <bytes>`, the seat's rings as every shared-memory peer; on another machine it runs behind `graphlink-bridge own`. docs/design.md is the reference.
