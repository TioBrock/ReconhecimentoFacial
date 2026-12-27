# Auditoria de modelos, runtime e licenças

Hashes abaixo foram calculados nos arquivos locais. Licença permissiva de
código/peso não prova direitos sobre todos os dados usados para treinamento;
esta tabela não substitui revisão jurídica para venda ou uso escolar.

| Componente | Arquivo | Origem | SHA-256 verificado | Licença do código | Licença dos pesos | Proveniência dos dados de treino | Ação antes da produção |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YuNet | `face_detection_yunet_2026may.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0` | MIT no diretório do modelo | MIT no diretório do modelo | WIDER Face indicado upstream; revisar termos/direitos da fonte | Revisão jurídica da fonte e uso comercial |
| SFace | `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0 no diretório do modelo | Apache-2.0 no diretório do modelo | README não estabelece cadeia completa de dados de treino | Revisar dados/termos; manter como baseline |
| AuraFace | `glintr100.onnx` | [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` | Apache-2.0 declarado no repositório/model card | Apache-2.0 declarado no repositório/model card | Card diz dataset comercial de várias fontes, sem cadeia detalhada; insuficiente para afirmar risco jurídico zero | Revisão jurídica obrigatória da licença e cadeia dos dados antes de comercializar/implantar |
| MiniFASNetV2 | `2.7_80x80_MiniFASNetV2.onnx` | Release pública `serengil/deepface_models`; família MiniFASNet de Silent-Face-Anti-Spoofing | `2e0b0bdcdaf2ed0e8ceae7a8588a8b029c0f1bf2b15876eee942b68ce51bbb29` | Apache-2.0 no código upstream Silent-Face-Anti-Spoofing | O arquivo é distribuído pela release `deepface_models`; não há prova separada dos direitos do peso nesta auditoria | Origem integral dos dados de treino não identificada | Confirmar licença/proveniência do arquivo antes da implantação |
| MiniFASNetV1SE | `4_0_0_80x80_MiniFASNetV1SE.onnx` | Release pública `serengil/deepface_models`; família MiniFASNet de Silent-Face-Anti-Spoofing | `1e2645be6e42759714f19ee23641366cf3d86cba5f169964880894a1fc188275` | Apache-2.0 no código upstream Silent-Face-Anti-Spoofing | O arquivo é distribuído pela release `deepface_models`; não há prova separada dos direitos do peso nesta auditoria | Origem integral dos dados de treino não identificada | Confirmar licença/proveniência do arquivo antes da implantação |
| OpenCV runtime | Pacote `opencv-contrib-python-headless==5.1.0.95` | PyPI | Não se aplica ao pacote | Apache-2.0 | Não se aplica | Não se aplica | Revisar avisos de terceiros empacotados |
| ONNX Runtime | Pacote `onnxruntime==1.32.0` | PyPI | Não se aplica ao pacote | MIT | Não se aplica | Não se aplica | Gerar SBOM e revisar dependências transitivas |

## Engines e processamento

- `FACE_MODEL=SFace`: YuNet detecta e fornece cinco landmarks; `FaceRecognizerSF`
  alinha e calcula embedding de 128 dimensões.
- `FACE_MODEL=AuraFace`: mesmo YuNet; affine similarity com cinco pontos para
  112×112, BGR→RGB, CHW, normalização `[-1,1]`, saída L2-normalizada de 512
  dimensões. A ordem dos landmarks usa YuNet right-eye, left-eye, nose,
  right-mouth, left-mouth e deve ser validada em benchmark antes de promover.
- Os dois modelos MiniFASNet executam via ONNX Runtime usando a mesma bbox
  YuNet, scales 2.7/4.0, crop 80×80 em BGR e escala de pixels [0,255]. A decisão
  exige label real e `ANTI_SPOOF_MIN_SCORE`; exceções reprovam a captura.
- Sessões ONNX usam CPU, `ORT_ENABLE_ALL` e `ORT_INTRA_OP_THREADS` configurável.
- O runtime depende apenas de OpenCV (SFace/YuNet) e ONNX Runtime (AuraFace e
  MiniFASNet); os pacotes Python DeepFace, Dlib e CMake não são instalados nem
  importados.
- Não há pesos InsightFace, AdaFace, EdgeFace, FaceNet512 nem InspireFace no
  caminho do projeto. Só `glintr100.onnx` é buscado para AuraFace.

## Provisão dos pesos

`scripts/download_models.py` baixa apenas os arquivos associados a
`FACE_MODEL` e confere SHA-256. Os modelos ficam em `WEIGHTS_DIR` (padrão
`data/weights/`), fora do Git. SFace permanece baseline. AuraFace só deve virar padrão após
benchmark LFW reproduzível demonstrar melhoria real com latência aceitável; o
resultado não substitui validação independente em câmera real.

## Referências oficiais

- [Licença/README SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- [Licença/README YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [Card, pesos e licença declarada AuraFace](https://huggingface.co/fal/AuraFace-v1)
- [Licença do código Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE)
