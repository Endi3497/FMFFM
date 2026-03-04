import torch
import torch.nn as nn
import pennylane as qml
import numpy as np

# ==========================================
# 1. Feature Compressors (PyTorch Native)
# ==========================================
class FeatureCompressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, output_dim=30, dropout=0.1):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, output_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

    def forward(self, x):
        return self.net(x)


class PennyLaneVQCAttention(nn.Module):
    def __init__(self, num_qubits, num_layers):
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        
        self.dev = qml.device("default.qubit", wires=num_qubits)
        
        # [수정 1] Native 모델과 동일하게 파라미터를 2개로 분리하고 0으로 초기화
        self.theta_ry = nn.Parameter(torch.zeros(num_layers, num_qubits))
        self.theta_rz = nn.Parameter(torch.zeros(num_layers, num_qubits))

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def _circuit(inputs, ry_params, rz_params):
            # inputs: [Batch*Patches, N]
            # 정규화는 외부에서 수행된 값을 사용 (AmplitudeEmbedding)
            qml.AmplitudeEmbedding(features=inputs, wires=range(num_qubits), normalize=False)

            for layer in range(num_layers):
                # 1. Ry Layer
                for q in range(num_qubits):
                    qml.RY(ry_params[layer, q], wires=q)
                
                # 2. Rz Layer
                for q in range(num_qubits):
                    qml.RZ(rz_params[layer, q], wires=q)
                
                # 3. CNOT Ring (Native와 동일한 순서: 0->1, 1->2, ..., last->0)
                for q in range(num_qubits):
                    qml.CNOT(wires=[q, (q + 1) % num_qubits])

            # Native 모델은 complex64(cfloat)를 사용하므로 여기서 타입이 맞아야 함
            return qml.state()

        self.qnode = _circuit

    def forward(self, x):
        # x: [Batch * Patches, Feature_Dim]
        
        # [수정 2] Native 모델과 동일한 epsilon (1e-8) 사용
        # Native: norm = feats.norm(dim=-1, keepdim=True) + 1e-8
        x_norm = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        
        # 2. Quantum Circuit 실행
        # 파라미터를 분리해서 전달
        states = self.qnode(x_norm, self.theta_ry, self.theta_rz)
        
        # [수정 3] 데이터 타입 강제 일치 (complex64)
        # PennyLane이 내부적으로 complex128을 쓸 수 있으므로, Native와 연산을 맞추기 위해 캐스팅
        if states.dtype != torch.complex64:
            states = states.to(torch.complex64)
        
        return states, x_norm
# ==========================================
# 3. Main Model (수정됨)
# ==========================================
class HybridQViTEndToEnd(nn.Module):
    def __init__(
        self,
        num_patches=16,
        raw_feature_dim=2048,
        compressed_dim=None,
        mlp_hidden_dim=512,
        mlp_dropout=0.0,
        num_qubits=7,
        num_layers=1,
        compressor_type="mlp",
        num_classes=1,
        cls_hidden_dim=0,
        cls_dropout=0.0,
        attn_activation="softmax",
    ):
        super().__init__()
        self.num_patches = num_patches
        self.raw_feature_dim = raw_feature_dim
        self.num_qubits = num_qubits
        expected_dim = 2 ** num_qubits
        self.compressed_dim = compressed_dim or expected_dim
        self.num_classes = num_classes
        self.attn_activation = attn_activation.lower()

        if raw_feature_dim % 2 != 0:
            raise ValueError(f"raw_feature_dim must be even (got {raw_feature_dim})")
        if self.compressed_dim % 2 != 0:
            raise ValueError(f"compressed_dim must be even (got {self.compressed_dim})")
        if self.compressed_dim != expected_dim:
            raise ValueError(f"compressed_dim must be 2**num_qubits ({expected_dim}), got {self.compressed_dim}")

        half_in = raw_feature_dim // 2
        half_out = self.compressed_dim // 2

        # Separate compressors for local/global halves
        self.feature_mlp_local = FeatureCompressor(
            input_dim=half_in,
            hidden_dim=mlp_hidden_dim,
            output_dim=half_out,
            dropout=mlp_dropout,
        )
        self.feature_mlp_global = FeatureCompressor(
            input_dim=half_in,
            hidden_dim=mlp_hidden_dim,
            output_dim=half_out,
            dropout=mlp_dropout,
        )
        ctype = compressor_type.lower()
        if ctype != "mlp":
            raise ValueError(f"Unsupported compressor_type '{compressor_type}'; expected 'mlp'")
        self.compressor_type = ctype

        # PennyLane VQC based attention (statevector)
        self.quantum_layer = PennyLaneVQCAttention(num_qubits=num_qubits, num_layers=num_layers)
        self.softmax = nn.Softmax(dim=-1)
        if self.attn_activation not in {"softmax", "sigmoid"}:
            raise ValueError(f"Unsupported attn_activation '{attn_activation}', choose 'softmax' or 'sigmoid'")

        if cls_hidden_dim and cls_hidden_dim > 0:
            self.classifier = nn.Sequential(
                nn.LayerNorm(self.compressed_dim),
                nn.Linear(self.compressed_dim, cls_hidden_dim),
                nn.GELU(),
                nn.Dropout(cls_dropout),
                nn.Linear(cls_hidden_dim, num_classes),
            )
        else:
            self.classifier = nn.Linear(self.compressed_dim, num_classes)

    def forward(self, x):
        # ... (Feature Compression 부분 동일) ...
        half = self.raw_feature_dim // 2
        local_c = self.feature_mlp_local(x[..., :half])
        global_c = self.feature_mlp_global(x[..., half:])
        compressed = torch.cat([local_c, global_c], dim=-1) # [B, P, D]

        B, P, D = compressed.shape
        compressed_flat = compressed.view(B*P, D)

        # 1. Quantum States 추출
        # states: 변환된 상태 (Query), inputs: 원래 상태 (Key)
        states_flat, inputs_flat = self.quantum_layer(compressed_flat)
        
        states = states_flat.view(B, P, -1)     # [B, P, 2^N] (Complex)
        inputs = inputs_flat.view(B, P, -1)     # [B, P, 2^N] (Real -> Complex cast 필요)

        # 2. Patch-to-Patch Attention Score 계산 (PyTorch Native와 동일 방식)
        # Overlap = <Psi_transformed | Phi_original>
        # [B, P, D] x [B, D, P] -> [B, P, P]
        
        # inputs는 실수였으므로 복소수 타입으로 맞춰줌
        inputs = inputs.to(states.dtype) 
        
        overlaps = torch.matmul(states, inputs.conj().transpose(-2, -1))
        attn_scores = overlaps.abs().pow(2) # [B, P, P]

        # 3. Values (Context에 섞을 정보)
        # 여기서는 변환된 상태의 확률 분포를 Value로 사용
        values = states.abs().pow(2)        # [B, P, D]

        # 4. Aggregation
        if self.attn_activation == "softmax":
            attn_weights = self.softmax(attn_scores)   # [B, P, P] row-normalized
        else:  # sigmoid
            attn_weights = torch.sigmoid(attn_scores)  # elementwise gating, not normalized
        context = torch.matmul(attn_weights, values)   # [B, P, D]
        
        # 최종적으로 하나의 벡터로 합침 (Mean Pooling or CLS)
        bag_representation = context.mean(dim=1)
        
        logits = self.classifier(bag_representation)
        
        return logits, attn_weights
