//! Minimal valid ONNX `ModelProto` and WordPiece `tokenizer.json` builders for integration tests.

#![allow(dead_code)]

use prost::Message;
use prost::encoding::{WireType, encode_varint};

pub(crate) const EMBEDDING_DIM: usize = 4;
pub(crate) const VOCAB_SIZE: usize = 10;

pub(crate) const ONNX_TYPE_FLOAT: i32 = 1;
pub(crate) const ONNX_TYPE_INT32: i32 = 6;
pub(crate) const ONNX_TYPE_INT64: i32 = 7;
pub(crate) const ONNX_TYPE_BOOL: i32 = 9;
pub(crate) const ONNX_TYPE_FLOAT16: i32 = 10;

#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(int64, tag = "1")]
    ir_version: i64,
    #[prost(message, repeated, tag = "8")]
    opset_import: Vec<OperatorSetIdProto>,
    #[prost(string, tag = "2")]
    producer_name: String,
    #[prost(string, tag = "3")]
    producer_version: String,
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
}

#[derive(Clone, PartialEq, Message)]
struct OperatorSetIdProto {
    #[prost(string, tag = "1")]
    domain: String,
    #[prost(int64, tag = "2")]
    version: i64,
}

#[derive(Clone, PartialEq, Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    node: Vec<NodeProto>,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<TensorProto>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<ValueInfoProto>,
}

#[derive(Clone, PartialEq, Message)]
struct NodeProto {
    #[prost(string, repeated, tag = "1")]
    input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "3")]
    name: String,
    #[prost(string, tag = "4")]
    op_type: String,
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<AttributeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct AttributeProto {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(int64, tag = "3")]
    i: i64,
    #[prost(message, optional, tag = "6")]
    g: Option<GraphProto>,
    #[prost(int32, tag = "20")]
    r#type: i32,
}

#[derive(Clone, PartialEq, Message)]
struct ValueInfoProto {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    r#type: Option<TypeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TypeProto {
    #[prost(message, optional, tag = "1")]
    tensor_type: Option<TensorTypeProto>,
    #[prost(message, optional, tag = "4")]
    sequence_type: Option<Box<SequenceTypeProto>>,
    #[prost(message, optional, tag = "9")]
    optional_type: Option<Box<OptionalTypeProto>>,
}

#[derive(Clone, PartialEq, Message)]
struct SequenceTypeProto {
    #[prost(message, optional, tag = "1")]
    elem_type: Option<Box<TypeProto>>,
}

#[derive(Clone, PartialEq, Message)]
struct OptionalTypeProto {
    #[prost(message, optional, tag = "1")]
    elem_type: Option<Box<TypeProto>>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorTypeProto {
    #[prost(int32, tag = "1")]
    elem_type: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<TensorShapeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorShapeProto {
    #[prost(message, repeated, tag = "1")]
    dim: Vec<Dimension>,
}

#[derive(Clone, PartialEq, Message)]
struct Dimension {
    #[prost(oneof = "DimensionValue", tags = "1, 2")]
    value: Option<DimensionValue>,
}

#[derive(Clone, PartialEq, prost::Oneof)]
enum DimensionValue {
    #[prost(int64, tag = "1")]
    DimValue(i64),
    #[prost(string, tag = "2")]
    DimParam(String),
}

#[derive(Clone, PartialEq, Message)]
struct StringStringEntryProto {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Clone, PartialEq, Message)]
struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(float, repeated, tag = "4")]
    float_data: Vec<f32>,
    #[prost(int64, repeated, tag = "7")]
    int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(message, repeated, tag = "13")]
    external_data: Vec<StringStringEntryProto>,
    #[prost(int32, tag = "14")]
    data_location: i32,
}

fn dim_param(name: &str) -> Dimension {
    Dimension {
        value: Some(DimensionValue::DimParam(name.to_owned())),
    }
}

fn dim_value(val: i64) -> Dimension {
    Dimension {
        value: Some(DimensionValue::DimValue(val)),
    }
}

fn tensor_value_info(name: &str, elem_type: i32, dims: Vec<Dimension>) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            tensor_type: Some(TensorTypeProto {
                elem_type,
                shape: Some(TensorShapeProto { dim: dims }),
            }),
            sequence_type: None,
            optional_type: None,
        }),
    }
}

fn optional_tensor_value_info(name: &str, elem_type: i32, dims: Vec<Dimension>) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            tensor_type: None,
            sequence_type: None,
            optional_type: Some(Box::new(OptionalTypeProto {
                elem_type: Some(Box::new(TypeProto {
                    tensor_type: Some(TensorTypeProto {
                        elem_type,
                        shape: Some(TensorShapeProto { dim: dims }),
                    }),
                    sequence_type: None,
                    optional_type: None,
                })),
            })),
        }),
    }
}

fn int_attr(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_owned(),
        i: value,
        g: None,
        r#type: 2, // AttributeProto.INT
    }
}

fn graph_attr(name: &str, graph: GraphProto) -> AttributeProto {
    AttributeProto {
        name: name.to_owned(),
        i: 0,
        g: Some(graph),
        r#type: 5, // AttributeProto.GRAPH
    }
}

fn external_f32_initializer(name: &str, dims: Vec<i64>, location: &str, byte_len: usize) -> TensorProto {
    TensorProto {
        dims,
        data_type: ONNX_TYPE_FLOAT,
        float_data: Vec::new(),
        int64_data: Vec::new(),
        name: name.to_owned(),
        external_data: vec![
            StringStringEntryProto {
                key: "location".to_owned(),
                value: location.to_owned(),
            },
            StringStringEntryProto {
                key: "offset".to_owned(),
                value: "0".to_owned(),
            },
            StringStringEntryProto {
                key: "length".to_owned(),
                value: byte_len.to_string(),
            },
        ],
        data_location: 1, // TensorProto.EXTERNAL
    }
}

/// Builds a valid ONNX `Add(x, external_bias)` graph whose `[1, 3]` f32 bias initializer lives
/// in an external data file at `location`, returning `(model_bytes, external_weights_bytes)`.
pub(crate) fn build_external_bias_add_model(location: &str, bias: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
    let mut ext_bytes = Vec::with_capacity(12);
    for val in bias {
        ext_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let shape = vec![dim_value(1), dim_value(3)];
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned(), "ext_bias".to_owned()],
                output: vec!["y".to_owned()],
                name: "add_ext_bias".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "external_bias_graph".to_owned(),
            initializer: vec![external_f32_initializer(
                "ext_bias",
                vec![1, 3],
                location,
                ext_bytes.len(),
            )],
            input: vec![tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone())],
            output: vec![tensor_value_info("y", ONNX_TYPE_FLOAT, shape)],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

/// Builds a valid ONNX `Add(x, sp_bias)` graph whose `[1, 3]` f32 bias lives in a top-level
/// `GraphProto.sparse_initializer` (field 15) referencing external data at `location`.
pub(crate) fn build_sparse_external_bias_add_model(location: &str, bias: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
    #[derive(Clone, PartialEq, Message)]
    struct SparseTensorProto {
        #[prost(message, optional, tag = "1")]
        values: Option<TensorProto>,
        #[prost(message, optional, tag = "2")]
        indices: Option<TensorProto>,
        #[prost(int64, repeated, tag = "3")]
        dims: Vec<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct SparseGraphProto {
        #[prost(message, repeated, tag = "1")]
        node: Vec<NodeProto>,
        #[prost(string, tag = "2")]
        name: String,
        #[prost(message, repeated, tag = "11")]
        input: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "12")]
        output: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "15")]
        sparse_initializer: Vec<SparseTensorProto>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct SparseModelProto {
        #[prost(int64, tag = "1")]
        ir_version: i64,
        #[prost(message, repeated, tag = "8")]
        opset_import: Vec<OperatorSetIdProto>,
        #[prost(string, tag = "2")]
        producer_name: String,
        #[prost(string, tag = "3")]
        producer_version: String,
        #[prost(message, optional, tag = "7")]
        graph: Option<SparseGraphProto>,
    }

    let mut ext_bytes = Vec::with_capacity(12);
    for val in bias {
        ext_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let shape = vec![dim_value(1), dim_value(3)];
    let model = SparseModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(SparseGraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned(), "sp_bias".to_owned()],
                output: vec!["y".to_owned()],
                name: "add_sparse_ext_bias".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "sparse_external_bias_graph".to_owned(),
            input: vec![tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone())],
            output: vec![tensor_value_info("y", ONNX_TYPE_FLOAT, shape)],
            sparse_initializer: vec![SparseTensorProto {
                values: Some(external_f32_initializer("sp_bias", vec![3], location, ext_bytes.len())),
                indices: Some(TensorProto {
                    dims: vec![3],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![0, 1, 2],
                    name: String::new(),
                    ..TensorProto::default()
                }),
                dims: vec![1, 3],
            }],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

/// Builds a valid ONNX `If` graph whose nested `then_branch` subgraph contains an external tensor
/// initializer at `location`, exercising recursive subgraph scanning.
pub(crate) fn build_external_subgraph_model(location: &str) -> (Vec<u8>, Vec<u8>) {
    let ext_vals = [7.0_f32, 8.0_f32];
    let mut ext_bytes = Vec::with_capacity(8);
    for val in ext_vals {
        ext_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let shape = vec![dim_value(2)];
    let then_branch = GraphProto {
        node: vec![NodeProto {
            input: vec!["sub_ext".to_owned()],
            output: vec!["then_out".to_owned()],
            name: "id_then".to_owned(),
            op_type: "Identity".to_owned(),
            attribute: Vec::new(),
        }],
        name: "then_graph".to_owned(),
        initializer: vec![external_f32_initializer(
            "sub_ext",
            vec![2],
            location,
            ext_bytes.len(),
        )],
        input: Vec::new(),
        output: vec![tensor_value_info("then_out", ONNX_TYPE_FLOAT, shape.clone())],
    };
    let else_branch = GraphProto {
        node: vec![NodeProto {
            input: vec!["else_const".to_owned()],
            output: vec!["else_out".to_owned()],
            name: "id_else".to_owned(),
            op_type: "Identity".to_owned(),
            attribute: Vec::new(),
        }],
        name: "else_graph".to_owned(),
        initializer: vec![TensorProto {
            dims: vec![2],
            data_type: ONNX_TYPE_FLOAT,
            float_data: vec![1.0, 2.0],
            int64_data: Vec::new(),
            name: "else_const".to_owned(),
            external_data: Vec::new(),
            data_location: 0,
        }],
        input: Vec::new(),
        output: vec![tensor_value_info("else_out", ONNX_TYPE_FLOAT, shape.clone())],
    };
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["cond".to_owned()],
                output: vec!["out".to_owned()],
                name: "if_node".to_owned(),
                op_type: "If".to_owned(),
                attribute: vec![
                    graph_attr("then_branch", then_branch),
                    graph_attr("else_branch", else_branch),
                ],
            }],
            name: "if_external_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info("cond", ONNX_TYPE_BOOL, Vec::new())],
            output: vec![tensor_value_info("out", ONNX_TYPE_FLOAT, shape)],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

/// Builds a valid ONNX embedding model with fixed `[1, fixed_seq]` `input_ids` that returns the
/// cast tensor shape `[1.0, fixed_seq as f32]` (`[1, 2]`) so ORT loads even `i64::MAX` cleanly.
pub(crate) fn build_fixed_seq_shape_probe_embedding_model(fixed_seq: i64) -> Vec<u8> {
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["input_ids".to_owned()],
                    output: vec!["shape_i64".to_owned()],
                    name: "shape_node".to_owned(),
                    op_type: "Shape".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["shape_i64".to_owned()],
                    output: vec!["shape_f32".to_owned()],
                    name: "cast_node".to_owned(),
                    op_type: "Cast".to_owned(),
                    attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
                },
                NodeProto {
                    input: vec!["shape_f32".to_owned(), "out_shape".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "reshape_node".to_owned(),
                    op_type: "Reshape".to_owned(),
                    attribute: Vec::new(),
                },
            ],
            name: "fixed_seq_shape_probe_graph".to_owned(),
            initializer: vec![TensorProto {
                dims: vec![2],
                data_type: ONNX_TYPE_INT64,
                float_data: Vec::new(),
                int64_data: vec![1, 2],
                name: "out_shape".to_owned(),
                external_data: Vec::new(),
                data_location: 0,
            }],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(1), dim_value(fixed_seq)],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_value(1), dim_value(2)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds a fixed-batch (`[2, seq]`) unmasked pre-pooled rank-2 embedding model that adds a
/// row-specific `[2, 1]` bias (`[[10.0], [20.0]]`) after mean pooling across sequence tokens.
pub(crate) fn build_fixed_batch_row_biased_unmasked_embedding_model() -> Vec<u8> {
    let table_flat: Vec<f32> = embedding_table_rows().into_iter().flatten().collect();
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["token_hidden".to_owned()],
                    name: "gather_embeddings".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["token_hidden".to_owned(), "reduce_axis".to_owned()],
                    output: vec!["mean_pooled".to_owned()],
                    name: "reduce_mean_seq".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 0)],
                },
                NodeProto {
                    input: vec!["mean_pooled".to_owned(), "row_bias".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "add_row_bias".to_owned(),
                    op_type: "Add".to_owned(),
                    attribute: Vec::new(),
                },
            ],
            name: "fixed_batch_row_biased_unmasked_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    external_data: Vec::new(),
                    data_location: 0,
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "reduce_axis".to_owned(),
                    external_data: Vec::new(),
                    data_location: 0,
                },
                TensorProto {
                    dims: vec![2, 1],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: vec![10.0, 20.0],
                    int64_data: Vec::new(),
                    name: "row_bias".to_owned(),
                    external_data: Vec::new(),
                    data_location: 0,
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(2), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_value(2), dim_value(EMBEDDING_DIM as i64)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Deterministic `[VOCAB_SIZE, EMBEDDING_DIM]` lookup table used by the Gather embedding model.
pub(crate) fn embedding_table_rows() -> [[f32; EMBEDDING_DIM]; VOCAB_SIZE] {
    [
        [0.0, 0.0, 0.0, 0.0], // 0: [PAD]
        [1.0, 0.0, 0.0, 0.0], // 1: [UNK]
        [0.0, 1.0, 0.0, 0.0], // 2: [CLS]
        [0.0, 0.0, 1.0, 0.0], // 3: [SEP]
        [1.0, 2.0, 0.0, 0.0], // 4: hello
        [0.0, 2.0, 1.0, 0.0], // 5: world
        [0.0, 0.0, 2.0, 1.0], // 6: rust
        [2.0, 0.0, 0.0, 1.0], // 7: onnx
        [1.0, 1.0, 1.0, 1.0], // 8: ##s
        [0.5, 0.5, 0.5, 0.5], // 9: local
    ]
}

/// Builds a valid ONNX `Add` (`f32`) graph with dynamic batch dim `[batch, 3]`.
pub(crate) fn build_add_f32_model() -> Vec<u8> {
    let shape = vec![dim_param("batch"), dim_value(3)];
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["a".to_owned(), "b".to_owned()],
                output: vec!["sum".to_owned()],
                name: "add_node".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "add_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![
                tensor_value_info("a", ONNX_TYPE_FLOAT, shape.clone()),
                tensor_value_info("b", ONNX_TYPE_FLOAT, shape.clone()),
            ],
            output: vec![tensor_value_info("sum", ONNX_TYPE_FLOAT, shape)],
        }),
    };
    model.encode_to_vec()
}

/// Builds a valid ONNX `Identity` graph for arbitrary dtype and shape.
pub(crate) fn build_identity_model(elem_type: i32, dims: Vec<Option<i64>>) -> Vec<u8> {
    let proto_dims: Vec<Dimension> = dims
        .into_iter()
        .enumerate()
        .map(|(i, d)| match d {
            Some(v) => dim_value(v),
            None => dim_param(&format!("d{i}")),
        })
        .collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned()],
                output: vec!["y".to_owned()],
                name: "identity_node".to_owned(),
                op_type: "Identity".to_owned(),
                attribute: Vec::new(),
            }],
            name: "identity_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info("x", elem_type, proto_dims.clone())],
            output: vec![tensor_value_info("y", elem_type, proto_dims)],
        }),
    };
    model.encode_to_vec()
}

/// Builds a valid ONNX opset-15 graph with a required `x: float[1, 3]` input and an optional
/// `opt_bias: optional(float[1, 3])` input, emitting `out_x: float[1, 3]` and `has_opt: bool[]`.
pub(crate) fn build_optional_input_model() -> Vec<u8> {
    let shape = vec![dim_value(1), dim_value(3)];
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 15,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["x".to_owned()],
                    output: vec!["out_x".to_owned()],
                    name: "id_x".to_owned(),
                    op_type: "Identity".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["opt_bias".to_owned()],
                    output: vec!["has_opt".to_owned()],
                    name: "check_opt".to_owned(),
                    op_type: "OptionalHasElement".to_owned(),
                    attribute: Vec::new(),
                },
            ],
            name: "optional_input_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![
                tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone()),
                optional_tensor_value_info("opt_bias", ONNX_TYPE_FLOAT, shape.clone()),
            ],
            output: vec![
                tensor_value_info("out_x", ONNX_TYPE_FLOAT, shape),
                tensor_value_info("has_opt", ONNX_TYPE_BOOL, Vec::new()),
            ],
        }),
    }
    .encode_to_vec()
}

/// Builds a valid ONNX graph with two independent parallel compute branches (`a + b` and `a * b`)
/// merged by a final `Add`, useful for verifying `inter_op_threads` sequential vs parallel execution.
pub(crate) fn build_parallel_branches_f32_model() -> Vec<u8> {
    let shape = vec![dim_param("batch"), dim_value(4)];
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["a".to_owned(), "b".to_owned()],
                    output: vec!["branch_add".to_owned()],
                    name: "branch_add_node".to_owned(),
                    op_type: "Add".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["a".to_owned(), "b".to_owned()],
                    output: vec!["branch_mul".to_owned()],
                    name: "branch_mul_node".to_owned(),
                    op_type: "Mul".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["branch_add".to_owned(), "branch_mul".to_owned()],
                    output: vec!["combined".to_owned()],
                    name: "merge_node".to_owned(),
                    op_type: "Add".to_owned(),
                    attribute: Vec::new(),
                },
            ],
            name: "parallel_branches_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![
                tensor_value_info("a", ONNX_TYPE_FLOAT, shape.clone()),
                tensor_value_info("b", ONNX_TYPE_FLOAT, shape.clone()),
            ],
            output: vec![tensor_value_info("combined", ONNX_TYPE_FLOAT, shape)],
        }),
    }
    .encode_to_vec()
}

/// Builds a valid ONNX `Gather` embedding model:
/// `input_ids: int64[batch, seq]`, `attention_mask: int64[batch, seq]`
/// -> `last_hidden_state: float32[batch, seq, 4]` (or `sentence_embedding: float32[batch, 4]` if `pooled_output`).
pub(crate) fn build_gather_embedding_model(include_token_type_ids: bool, pooled_output: bool) -> Vec<u8> {
    let rows = embedding_table_rows();
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let mut initializers = vec![
        TensorProto {
            dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
            data_type: ONNX_TYPE_FLOAT,
            float_data: table_flat,
            int64_data: Vec::new(),
            name: "embedding_table".to_owned(),
            ..TensorProto::default()
        },
        TensorProto {
            dims: vec![1],
            data_type: ONNX_TYPE_INT64,
            float_data: Vec::new(),
            int64_data: vec![2],
            name: "unsq_axis".to_owned(),
            ..TensorProto::default()
        },
    ];

    let mut nodes = vec![
        NodeProto {
            input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
            output: vec!["gathered".to_owned()],
            name: "gather_tokens".to_owned(),
            op_type: "Gather".to_owned(),
            attribute: vec![int_attr("axis", 0)],
        },
        NodeProto {
            input: vec!["attention_mask".to_owned()],
            output: vec!["mask_f32".to_owned()],
            name: "cast_mask".to_owned(),
            op_type: "Cast".to_owned(),
            attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
        },
        NodeProto {
            input: vec!["mask_f32".to_owned(), "unsq_axis".to_owned()],
            output: vec!["mask_3d".to_owned()],
            name: "unsqueeze_mask".to_owned(),
            op_type: "Unsqueeze".to_owned(),
            attribute: Vec::new(),
        },
        NodeProto {
            input: vec!["gathered".to_owned(), "mask_3d".to_owned()],
            output: vec!["masked_hidden".to_owned()],
            name: "apply_mask".to_owned(),
            op_type: "Mul".to_owned(),
            attribute: Vec::new(),
        },
    ];

    let mut inputs = vec![
        tensor_value_info("input_ids", ONNX_TYPE_INT64, vec![dim_param("batch"), dim_param("seq")]),
        tensor_value_info("attention_mask", ONNX_TYPE_INT64, vec![dim_param("batch"), dim_param("seq")]),
    ];

    let hidden_source = if include_token_type_ids {
        inputs.push(tensor_value_info(
            "token_type_ids",
            ONNX_TYPE_INT64,
            vec![dim_param("batch"), dim_param("seq")],
        ));
        initializers.push(TensorProto {
            dims: vec![1],
            data_type: ONNX_TYPE_FLOAT,
            float_data: vec![0.0],
            int64_data: Vec::new(),
            name: "zero_scale".to_owned(),
            ..TensorProto::default()
        });
        nodes.push(NodeProto {
            input: vec!["token_type_ids".to_owned()],
            output: vec!["tti_f32".to_owned()],
            name: "cast_tti".to_owned(),
            op_type: "Cast".to_owned(),
            attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
        });
        nodes.push(NodeProto {
            input: vec!["tti_f32".to_owned(), "zero_scale".to_owned()],
            output: vec!["tti_zero".to_owned()],
            name: "scale_tti".to_owned(),
            op_type: "Mul".to_owned(),
            attribute: Vec::new(),
        });
        nodes.push(NodeProto {
            input: vec!["tti_zero".to_owned(), "unsq_axis".to_owned()],
            output: vec!["tti_3d".to_owned()],
            name: "unsqueeze_tti".to_owned(),
            op_type: "Unsqueeze".to_owned(),
            attribute: Vec::new(),
        });
        nodes.push(NodeProto {
            input: vec!["masked_hidden".to_owned(), "tti_3d".to_owned()],
            output: vec!["hidden_with_tti".to_owned()],
            name: "add_tti_zero".to_owned(),
            op_type: "Add".to_owned(),
            attribute: Vec::new(),
        });
        "hidden_with_tti"
    } else {
        "masked_hidden"
    };

    let output = if pooled_output {
        initializers.push(TensorProto {
            dims: vec![1],
            data_type: ONNX_TYPE_INT64,
            float_data: Vec::new(),
            int64_data: vec![1],
            name: "reduce_axis".to_owned(),
            ..TensorProto::default()
        });
        nodes.push(NodeProto {
            input: vec![hidden_source.to_owned(), "reduce_axis".to_owned()],
            output: vec!["sentence_embedding".to_owned()],
            name: "mean_pool".to_owned(),
            op_type: "ReduceMean".to_owned(),
            attribute: vec![int_attr("keepdims", 0)],
        });
        tensor_value_info(
            "sentence_embedding",
            ONNX_TYPE_FLOAT,
            vec![dim_param("batch"), dim_value(EMBEDDING_DIM as i64)],
        )
    } else {
        nodes.push(NodeProto {
            input: vec![hidden_source.to_owned()],
            output: vec!["last_hidden_state".to_owned()],
            name: "output_identity".to_owned(),
            op_type: "Identity".to_owned(),
            attribute: Vec::new(),
        });
        tensor_value_info(
            "last_hidden_state",
            ONNX_TYPE_FLOAT,
            vec![
                dim_param("batch"),
                dim_param("seq"),
                dim_value(EMBEDDING_DIM as i64),
            ],
        )
    };

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: nodes,
            name: "gather_embedding_graph".to_owned(),
            initializer: initializers,
            input: inputs,
            output: vec![output],
        }),
    };
    model.encode_to_vec()
}

/// Builds a rank-3 ONNX embedding model where `[PAD]` (id `0`) maps to a non-zero hidden vector
/// `[9.0, 8.0, 7.0, 6.0]` and outputs unmasked `last_hidden_state` directly, so pooling must
/// strictly respect `attention_mask`.
pub(crate) fn build_unmasked_nonzero_pad_embedding_model() -> Vec<u8> {
    let mut rows = embedding_table_rows();
    rows[0] = [9.0, 8.0, 7.0, 6.0];
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                output: vec!["last_hidden_state".to_owned()],
                name: "gather_unmasked".to_owned(),
                op_type: "Gather".to_owned(),
                attribute: vec![int_attr("axis", 0)],
            }],
            name: "unmasked_pad_embedding_graph".to_owned(),
            initializer: vec![TensorProto {
                dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                data_type: ONNX_TYPE_FLOAT,
                float_data: table_flat,
                int64_data: Vec::new(),
                name: "embedding_table".to_owned(),
                ..TensorProto::default()
            }],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "last_hidden_state",
                ONNX_TYPE_FLOAT,
                vec![
                    dim_param("batch"),
                    dim_param("seq"),
                    dim_value(EMBEDDING_DIM as i64),
                ],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked pre-pooled rank-2 ONNX embedding model (`input_ids` only, internal
/// `ReduceMean` over sequence axis) with configurable zero or non-zero `[PAD]` row.
pub(crate) fn build_prepooled_unmasked_embedding_model(nonzero_pad: bool) -> Vec<u8> {
    let mut rows = embedding_table_rows();
    if nonzero_pad {
        rows[0] = [9.0, 8.0, 7.0, 6.0];
    }
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["gathered".to_owned()],
                    name: "gather_tokens".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["gathered".to_owned(), "reduce_axis".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "mean_pool".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 0)],
                },
            ],
            name: "prepooled_unmasked_embedding_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "reduce_axis".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_param("batch"), dim_value(EMBEDDING_DIM as i64)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an ONNX embedding model with two outputs: a valid `sentence_embedding: float32[batch, 4]`
/// and an unsupported auxiliary `aux_u16: uint16[batch, seq]` output.
pub(crate) fn build_embedding_model_with_unsupported_aux_output() -> Vec<u8> {
    const ONNX_TYPE_UINT16: i32 = 4;

    let rows = embedding_table_rows();
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["gathered".to_owned()],
                    name: "gather_tokens".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["gathered".to_owned(), "reduce_axis".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "mean_pool".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 0)],
                },
                NodeProto {
                    input: vec!["input_ids".to_owned()],
                    output: vec!["aux_u16".to_owned()],
                    name: "cast_aux_u16".to_owned(),
                    op_type: "Cast".to_owned(),
                    attribute: vec![int_attr("to", i64::from(ONNX_TYPE_UINT16))],
                },
            ],
            name: "embedding_with_aux_u16_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "reduce_axis".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![
                tensor_value_info(
                    "sentence_embedding",
                    ONNX_TYPE_FLOAT,
                    vec![dim_param("batch"), dim_value(EMBEDDING_DIM as i64)],
                ),
                tensor_value_info("aux_u16", ONNX_TYPE_UINT16, vec![dim_param("batch"), dim_param("seq")]),
            ],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked rank-3 ONNX embedding model with a fixed batch dimension
/// (`input_ids: int64[fixed_batch, seq]` -> `last_hidden_state: float32[fixed_batch, seq, 4]`).
pub(crate) fn build_fixed_batch_unmasked_embedding_model(fixed_batch: i64) -> Vec<u8> {
    let rows = embedding_table_rows();
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                output: vec!["last_hidden_state".to_owned()],
                name: "gather_fixed_batch".to_owned(),
                op_type: "Gather".to_owned(),
                attribute: vec![int_attr("axis", 0)],
            }],
            name: "fixed_batch_unmasked_embedding_graph".to_owned(),
            initializer: vec![TensorProto {
                dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                data_type: ONNX_TYPE_FLOAT,
                float_data: table_flat,
                int64_data: Vec::new(),
                name: "embedding_table".to_owned(),
                ..TensorProto::default()
            }],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(fixed_batch), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "last_hidden_state",
                ONNX_TYPE_FLOAT,
                vec![
                    dim_value(fixed_batch),
                    dim_param("seq"),
                    dim_value(EMBEDDING_DIM as i64),
                ],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked rank-2 ONNX model whose dynamic hidden dimension equals the input sequence
/// length (`input_ids: int64[batch, seq]` -> `sentence_embedding: float32[batch, dyn_hidden]`),
/// triggering a grouped hidden-dimension mismatch when mixed-length texts are passed together.
pub(crate) fn build_dynamic_seq_dim_unmasked_embedding_model() -> Vec<u8> {
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["input_ids".to_owned()],
                output: vec!["sentence_embedding".to_owned()],
                name: "cast_ids_to_f32".to_owned(),
                op_type: "Cast".to_owned(),
                attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
            }],
            name: "dynamic_seq_dim_unmasked_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_param("batch"), dim_param("dyn_hidden")],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked pre-pooled rank-2 ONNX embedding model with a fixed batch dimension
/// (`input_ids: int64[fixed_batch, seq]` -> `sentence_embedding: float32[fixed_batch, 4]`).
pub(crate) fn build_fixed_batch_prepooled_unmasked_embedding_model(
    fixed_batch: i64,
    nonzero_pad: bool,
) -> Vec<u8> {
    let mut rows = embedding_table_rows();
    if nonzero_pad {
        rows[0] = [9.0, -7.0, 5.0, -3.0];
    }
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["gathered".to_owned()],
                    name: "gather_fixed_batch_prepooled".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["gathered".to_owned(), "reduce_axis".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "mean_pool_fixed_batch".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 0)],
                },
            ],
            name: "fixed_batch_prepooled_unmasked_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "reduce_axis".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(fixed_batch), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_value(fixed_batch), dim_value(EMBEDDING_DIM as i64)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked pre-pooled rank-2 ONNX embedding model with both a fixed batch dimension
/// and a fixed sequence length (`input_ids: int64[fixed_batch, fixed_seq]` ->
/// `sentence_embedding: float32[fixed_batch, 4]`).
pub(crate) fn build_fixed_batch_and_seq_prepooled_unmasked_embedding_model(
    fixed_batch: i64,
    fixed_seq: i64,
) -> Vec<u8> {
    let rows = embedding_table_rows();
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["gathered".to_owned()],
                    name: "gather_fixed_batch_seq_prepooled".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["gathered".to_owned(), "reduce_axis".to_owned()],
                    output: vec!["sentence_embedding".to_owned()],
                    name: "mean_pool_fixed_batch_seq".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 0)],
                },
            ],
            name: "fixed_batch_and_seq_prepooled_unmasked_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "reduce_axis".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(fixed_batch), dim_value(fixed_seq)],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_value(fixed_batch), dim_value(EMBEDDING_DIM as i64)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds an unmasked rank-3 ONNX model with fixed batch size and cross-token sequence dependency:
/// `input_ids: int64[fixed_batch, seq]` -> `last_hidden_state: float32[fixed_batch, seq, 2]` where
/// each token vector is `[token_id, mean(input_ids)]`.
pub(crate) fn build_fixed_batch_rank3_cross_token_unmasked_model(fixed_batch: i64) -> Vec<u8> {
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["input_ids".to_owned()],
                    output: vec!["ids_f32".to_owned()],
                    name: "cast_ids".to_owned(),
                    op_type: "Cast".to_owned(),
                    attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
                },
                NodeProto {
                    input: vec!["ids_f32".to_owned(), "axis_2".to_owned()],
                    output: vec!["col0".to_owned()],
                    name: "unsqueeze_col0".to_owned(),
                    op_type: "Unsqueeze".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["ids_f32".to_owned(), "axis_1".to_owned()],
                    output: vec!["seq_mean".to_owned()],
                    name: "mean_across_seq".to_owned(),
                    op_type: "ReduceMean".to_owned(),
                    attribute: vec![int_attr("keepdims", 1)],
                },
                NodeProto {
                    input: vec!["seq_mean".to_owned(), "axis_2".to_owned()],
                    output: vec!["seq_mean_3d".to_owned()],
                    name: "unsqueeze_mean".to_owned(),
                    op_type: "Unsqueeze".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["col0".to_owned(), "col0".to_owned()],
                    output: vec!["zero_like_col0".to_owned()],
                    name: "zeros_col0".to_owned(),
                    op_type: "Sub".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["zero_like_col0".to_owned(), "seq_mean_3d".to_owned()],
                    output: vec!["col1".to_owned()],
                    name: "broadcast_mean".to_owned(),
                    op_type: "Add".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["col0".to_owned(), "col1".to_owned()],
                    output: vec!["last_hidden_state".to_owned()],
                    name: "concat_features".to_owned(),
                    op_type: "Concat".to_owned(),
                    attribute: vec![int_attr("axis", 2)],
                },
            ],
            name: "fixed_batch_rank3_cross_token_unmasked_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "axis_1".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![2],
                    name: "axis_2".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_value(fixed_batch), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "last_hidden_state",
                ONNX_TYPE_FLOAT,
                vec![dim_value(fixed_batch), dim_param("seq"), dim_value(2)],
            )],
        }),
    };
    model.encode_to_vec()
}

/// Builds a `WordPiece` `tokenizer.json` without `[CLS]`/`[SEP]` post-processing and with an
/// explicit truncation block (`"Left"` or `"Right"`).
pub(crate) fn build_bare_wordpiece_tokenizer_with_truncation(direction: &str, max_length: usize) -> Vec<u8> {
    let json = format!(
        r###"{{
  "version": "2.0",
  "truncation": {{
    "direction": "{direction}",
    "max_length": {max_length},
    "strategy": "LongestFirst",
    "stride": 0
  }},
  "padding": null,
  "added_tokens": [
    {{"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": {{
    "type": "BertNormalizer",
    "clean_text": true,
    "handle_chinese_chars": true,
    "strip_accents": null,
    "lowercase": true
  }},
  "pre_tokenizer": {{
    "type": "BertPreTokenizer"
  }},
  "post_processor": null,
  "decoder": {{
    "type": "WordPiece",
    "prefix": "##",
    "cleanup": true
  }},
  "model": {{
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {{
      "[PAD]": 0,
      "[UNK]": 1,
      "hello": 4,
      "world": 5,
      "rust": 6
    }}
  }}
}}"###
    );
    json.into_bytes()
}

/// Builds a `WordPiece` `tokenizer.json` without `[CLS]`/`[SEP]` post-processing so empty strings
/// encode to 0 tokens (`seq_len = 0`).
pub(crate) fn build_bare_wordpiece_tokenizer_json() -> Vec<u8> {
    let json = r###"{
  "version": "2.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "BertNormalizer",
    "clean_text": true,
    "handle_chinese_chars": true,
    "strip_accents": null,
    "lowercase": true
  },
  "pre_tokenizer": {
    "type": "BertPreTokenizer"
  },
  "post_processor": null,
  "decoder": {
    "type": "WordPiece",
    "prefix": "##",
    "cleanup": true
  },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "hello": 4,
      "world": 5,
      "rust": 6
    }
  }
}"###;
    json.as_bytes().to_vec()
}

/// Builds a canonical `WordPiece` `tokenizer.json` matching [`embedding_table_rows`].
pub(crate) fn build_wordpiece_tokenizer_json() -> Vec<u8> {
    let json = r###"{
  "version": "2.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "BertNormalizer",
    "clean_text": true,
    "handle_chinese_chars": true,
    "strip_accents": null,
    "lowercase": true
  },
  "pre_tokenizer": {
    "type": "BertPreTokenizer"
  },
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"ids": [2]},
      {"seq": "A"},
      {"ids": [3]}
    ],
    "pair": [
      {"ids": [2]},
      {"seq": "A"},
      {"ids": [3]},
      {"seq": "B", "type_id": 1},
      {"ids": [3], "type_id": 1}
    ]
  },
  "decoder": {
    "type": "WordPiece",
    "prefix": "##",
    "cleanup": true
  },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "[CLS]": 2,
      "[SEP]": 3,
      "hello": 4,
      "world": 5,
      "rust": 6,
      "onnx": 7,
      "##s": 8,
      "local": 9
    }
  }
}"###;
    json.as_bytes().to_vec()
}

/// Builds an opset-11 ONNX model whose input `input_seq` is a non-tensor `Sequence<Tensor<f32>>`.
pub(crate) fn build_sequence_input_model() -> Vec<u8> {
    let elem_tensor = TypeProto {
        tensor_type: Some(TensorTypeProto {
            elem_type: ONNX_TYPE_FLOAT,
            shape: Some(TensorShapeProto {
                dim: vec![Dimension {
                    value: Some(DimensionValue::DimValue(2)),
                }],
            }),
        }),
        sequence_type: None,
        optional_type: None,
    };
    let seq_input = ValueInfoProto {
        name: "input_seq".to_owned(),
        r#type: Some(TypeProto {
            tensor_type: None,
            sequence_type: Some(Box::new(SequenceTypeProto {
                elem_type: Some(Box::new(elem_tensor)),
            })),
            optional_type: None,
        }),
    };
    let len_output = ValueInfoProto {
        name: "seq_len".to_owned(),
        r#type: Some(TypeProto {
            tensor_type: Some(TensorTypeProto {
                elem_type: ONNX_TYPE_INT64,
                shape: Some(TensorShapeProto { dim: Vec::new() }),
            }),
            sequence_type: None,
            optional_type: None,
        }),
    };
    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 11,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "0.1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["input_seq".to_owned()],
                output: vec!["seq_len".to_owned()],
                name: "sequence_length".to_owned(),
                op_type: "SequenceLength".to_owned(),
                attribute: Vec::new(),
            }],
            name: "sequence_input_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![seq_input],
            output: vec![len_output],
        }),
    };
    model.encode_to_vec()
}

#[test]
fn builders_emit_non_empty_onnx_and_tokenizer_bytes() {
    let add = build_add_f32_model();
    assert!(!add.is_empty());
    let emb = build_gather_embedding_model(false, false);
    assert!(!emb.is_empty());
    let tok = build_wordpiece_tokenizer_json();
    assert!(!tok.is_empty());
    // Touch prost encoding helper so WireType import stays clean if needed.
    let mut buf = Vec::new();
    encode_varint(WireType::Varint as u64, &mut buf);
    assert!(!buf.is_empty());
}
