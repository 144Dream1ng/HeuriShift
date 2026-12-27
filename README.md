# HeuriShift · 6×6 Rush Hour에서 A*의 탐색량과 실행 시간

**[H0~H11 연구 결과 비교표](RESULTS.md)** · 인간 설계 휴리스틱, 기호 회귀, ResNet을 같은 문제에서 비교했다. 최대 거리 88문제에서 H4는 모두 최단으로 풀었고 기호 회귀 여섯 조건보다 평균 확장 수가 적었다.

## 후속 연구와 최종 평가

[최종 논문 PDF](output/pdf/HeuriShift.pdf) · [본문](PAPER.md) · [최종 평가 계획](PLAN_PHASE10.md) · [최종 분석표](results/phase10/summary.csv) · [탐색기 사용법](REPORT_NATIVE9.md)

**실험을 종료했다.** 첫 평가에서 학습한 동점 수식은 최적화 H2보다 평균 확장 수를 5.6% 줄였지만 평균 시간은 11.0% 늘었다. 별도 생성한 자료의 최대 거리 851개에서 같은 C 구현의 이진 힙을 순환 큐로 바꾸자 평균 시간이 16.3% 줄었다. 경로와 확장 수는 동일했다. Python 힙 대비 평균 시간 비 20.03배에는 C 전환과 구현 변경이 함께 포함된다.

## 최종 평가 자료와 검증

사전 계획 98a14da → 신규 성분 및 측정 코드 3a8ef8f → 45,954회 측정 결과 2d03b3a 순으로 보존했다. 1,009개 중 중복 9개를 제외했다. 1,000개 고유 성분에 상태 6,710,127개가 있고, 모든 상태가 해결 상태인 성분 149개를 평가에서 제외했다. 최대 거리와 무작위 시작점은 각각 851개다. 두 시작점이 같은 9개 성분도 계획대로 유지했다.

- [구성 및 시작점](results/phase10/components.json) · [중복 목록](results/phase10/duplicates.json) · [거리 원본](results/phase10/states.h5)
- [공통 경로](results/phase10/paths.csv) · [반복별 측정](results/phase10/runs.csv) · [재표집 분석](final10.py) · [검산 코드](verify10.py)
- [수식 탐색](REPORT_PHASE6_GP.md) · [첫 독립 평가](REPORT_PHASE7.md) · [증분 계산](REPORT_INCREMENTAL8.md) · [순환 큐](REPORT_NATIVE9.md)

Python 3.12.4 프로젝트 가상환경에서 저장된 자료를 읽기만 하는 검증 명령은 다음과 같다. 독립 검산기는 같은 보드 자료형을 사용하고, 별도 격자 이웃 구현으로 경로를 확인한다. 최종 검증 시에는 1,702개 시작점에서 독립 정방향 BFS로 최단거리도 대조했다.

~~~powershell
.\.venv\Scripts\python verify10.py results/phase10
.\.venv\Scripts\python -m unittest test_final10 -v
~~~

첫 명령은 851개 성분에서 C 순환 큐와 C 힙의 차이 −0.018038778ms와 95% 구간 [−0.029012164, −0.009910397]ms를 출력한다. 두 번째 명령은 저장한 HDF5와 성분 구성 및 최종 분석표를 대조한다. 전체 테스트는 native9.py로 라이브러리를 먼저 빌드하고 python -m unittest discover -q 로 실행한다. 라이브러리가 없으면 네이티브 차등 검사는 건너뛴다.

데이터 생성기 cohort10.py와 측정 진입점 final10.py --measure는 기존 기록을 덮어쓰지 않도록 설계했다. 새 실험이 필요하면 별도 연구 폴더에서 새 표본과 계획을 사용한다. PDF는 Windows 맑은 고딕과 reportlab 5.2.0을 사용하며 python paper_pdf.py 로 다시 만든다.

## 초기 연구 기록

아래는 개발 당시의 단계별 기록이다. 최종 해석은 위 논문을 참조한다.


## 2026-12-17 · Phase 4 ResNet 회귀

[연구 보고서](REPORT_PHASE4.md) · [PyTorch 가중치](results/phase4/best.pt) · [CPU 추론용 ONNX](results/phase4/distance.onnx) · [예측 오차](results/phase4/accuracy.csv) · [탐색 비교](results/phase4/comparison.csv)

6×6 전용 모델이다. 입력은 데이터셋과 동일한 순서의 5채널 이진 보드를 float32로 변환한 N×5×6×6 텐서다. 출력은 상태별 최단거리 예측값 한 개다. 기존 모델을 불러오려면 다음과 같이 실행한다.

~~~python
import h5py
import torch
from resnet import load_net

net = load_net("results/phase4/best.pt")
with h5py.File("results/dataset_v1/rush6.h5") as f, torch.inference_mode():
    x = f["balanced_0_12/boards"][::10750].astype("float32")
    print(net(torch.from_numpy(x)))
~~~

아래는 Windows의 Python 3.12 가상환경과 기존 Phase 2·3 결과를 사용하는 재실행 순서다. 첫 두 줄은 의존성이 설치돼 있다면 생략한다. 학습은 새 폴더를 지정한다. 학습 시드를 바꾸려면 train_resnet.py에 --seed 정수를 지정한다. 하드웨어에 따라 수치와 시간은 달라질 수 있다.

~~~powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-phase4.txt
.\.venv\Scripts\python.exe train_resnet.py rerun/phase4
.\.venv\Scripts\python.exe export_resnet.py rerun/phase4
.\.venv\Scripts\python.exe eval_resnet.py rerun/phase4
.\.venv\Scripts\python.exe neural_search.py rerun/phase4
.\.venv\Scripts\python.exe compare_astar.py rerun/phase4
.\.venv\Scripts\python.exe phase4_plot.py rerun/phase4
.\.venv\Scripts\python.exe -m unittest -v
~~~

단위 테스트는 results 아래 보존한 실험을 검사한다. 재실행 결과는 별도 경로에 남긴다. Phase 1~3만 설치한 환경에서는 `python -m unittest test_pilot test_six test_phase3`로 앞 단계만 검사한다.

## 2026-12-17 · Phase 3 전통 휴리스틱과 탐색

[연구 보고서](REPORT_PHASE3.md) · [허용성과 일관성](results/phase3/audit.csv) · [탐색 요약](results/phase3/benchmark/summary.csv) · [H4 실패 경로](results/phase3/h4_failures.json)

검증 성분 전체에서 H0~H4를 검사하고 두 표본에서 GBFS, A*, IDA*를 비교했다. 모델 비교에서는 [같은 출발점 목록](results/phase3/benchmark/panel.csv)을 재사용할 수 있다. 최종 테스트 세트는 이번 분석에 사용하지 않았다.

아래 명령을 순서대로 실행한다. 첫 명령은 새 출력 경로가 필요하다. 입력은 프로젝트의 results/dataset_v1/rush6.h5다. 테스트는 원래 보존한 results 폴더와 코드를 함께 검사한다.

~~~powershell
.\.venv\Scripts\python.exe audit_h.py rerun/phase3
.\.venv\Scripts\python.exe bench.py rerun/phase3
.\.venv\Scripts\python.exe h4_stress.py rerun/phase3
.\.venv\Scripts\python.exe -m unittest -v
~~~

## 2026-12-17 · Phase 2 데이터셋 v1

[데이터셋 보고서](REPORT_PHASE2.md) · [HDF5](results/dataset_v1/rush6.h5) · [분할 명세](results/dataset_v1/manifest.csv) · [거리별 분포](results/dataset_v1/distances.csv) · [검증 기록](results/dataset_v1/verified.json)

6×6, 목표 차량 포함 자동차 10대·트럭 2대. 연결 성분 1,000개를 train 800개, validation 100개, test 100개로 나누었다. 세 그룹 아래에 시드별 key, distance 전체 행이 있다. balanced_0_12는 훈련용으로만 만든 거리별 균등 표본이다. 모델 학습 시 행 순서를 섞는다.

~~~python
import h5py
from dataset import make_channels
from six import get_board
import json

with h5py.File("results/dataset_v1/rush6.h5", "r") as f:
    x = f["balanced_0_12/boards"][:64]  # uint8, (64, 5, 6, 6)
    y = f["balanced_0_12/index"][:64]["distance"]
    validation = f["validation"]
    ds = validation[next(iter(validation))]
    board = get_board(json.loads(ds.attrs["metadata"]))
    x_val = make_channels(board, ds[:64]["key"])
    y_val = ds[:64]["distance"]
~~~

재실행은 아래 순서대로 새 경로에서 한다. 기존 results/six/c26t2가 중복 검사의 기준이다. Python 3.12 가상환경 준비 방법은 아래 5×5 항목에 있다. 동시 실행 부담을 줄이려면 첫 명령에 `--jobs 1`을 붙인다.

~~~powershell
.\.venv\Scripts\python.exe phase2.py rerun/phase2
.\.venv\Scripts\python.exe extend_phase2.py rerun/phase2
.\.venv\Scripts\python.exe dataset.py rerun/phase2 rerun/dataset_v1
.\.venv\Scripts\python.exe verify_dataset.py rerun/phase2 rerun/dataset_v1
~~~

파일에는 측정 시간이 포함되므로 재실행 시 파일 해시는 달라질 수 있다. 상태 키, 거리, 성분 배정과 균등 학습 표본을 비교한다.

## 2026-12-17 · 6×6 사전 실험

[6×6 결과와 본실험 설계 제안](REPORT_6x6.md) · [차량 구성별 집계](results/six/conditions.csv) · [거리별 상태와 연결 성분 수](results/six/distances.csv) · [분할 비교](results/six/split_simulation.csv)

600개 연결 성분에서 3,993,702개 상태를 확인했다. 가장 긴 최단거리는 19회였다. 모든 상태에서 정답의 성립 조건을 검사하고, 각 성분의 최장 거리 문제 한 개씩을 정방향 BFS로 다시 풀었다.

아래 명령은 기존 5×5 실험과 같은 가상환경에서 순서대로 실행한다. 첫 명령에는 새 경로가 필요하다. 마지막 명령은 해당 경로의 분석 CSV와 summary.json을 다시 쓴다.

~~~powershell
.\.venv\Scripts\python.exe six.py rerun/six
.\.venv\Scripts\python.exe verify_six.py rerun/six
.\.venv\Scripts\python.exe analyze_six.py rerun/six
~~~

6×6의 states.h5는 시드별 key와 distance 두 열을 보관한다. 각 시드의 차량 정보는 데이터셋의 metadata 속성에 있다. 정방향 BFS의 경로와 확장 수는 forward.jsonl에 따로 저장한다. 5×5의 8열 형식과 구분한다.

## 2026-12-17 · 5×5 사전 실험

**검증한 43,302개 상태에서 다중 시작점 역방향 BFS와 개별 정방향 BFS의 최단거리가 모두 일치했다.** 이번 실험은 정답 생성기를 검증했다. 학습한 휴리스틱이 탐색량을 줄이는지는 후속 실험에서 평가한다.

[상세 실험 기록과 5회 해법](REPORT.md) · [기존 연구 설계](https://app.notion.com/p/435f350593bd81bfaa77ed9c0b4bc22c)

## 재실행

Windows PowerShell에서 이 폴더를 열고 실행한다. 기존 환경이 있다면 처음 두 줄은 생략한다. 실험마다 비어 있는 새 경로를 지정한다. 기존 경로에는 쓰지 않는다.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe pilot.py rerun/p56
.\.venv\Scripts\python.exe pilot.py rerun/p64 --extra 1
.\.venv\Scripts\python.exe pilot.py rerun/p72 --extra 2
~~~

기본 시드는 20261217부터 연속 100개다. 한 성분을 재현하려면 `--start 20261309 --count 1`을 덧붙인다. 최대 상주 메모리는 Windows의 peak_wset을 사용한다. 실행 시간과 메모리는 매번 달라질 수 있다.

## 파일과 데이터 형식

- [puzzle.py](puzzle.py)에서 해결 배치와 혼합 기수 상태 키를 만든다. [search.py](search.py)는 정수 키 탐색과 독립적인 튜플 기반 정방향 검색을 구현한다.
- [pilot.py](pilot.py)는 단계별로 새 프로세스를 실행하고 HDF5 저장 후 다시 읽어 원본과 대조한다. [test_pilot.py](test_pilot.py)는 이동 규칙과 기존 results 폴더의 실험 결과를 검증한다.
- [56%](results/p56/summary.json) · [64%](results/p64/summary.json) · [72%](results/p72/summary.json) 폴더에 계획과 코드 해시(plan.json), 시드별 초기 배치와 탐색 기록(discover.jsonl), 역방향 정답(reverse.jsonl), 정방향 검증(check.jsonl), 단계별 측정치(*.json), 집계(summary.json), 전체 상태(states.h5)를 두었다.
- states.h5의 각 데이터셋 이름은 해당 성분을 처음 생성한 시드다. metadata 속성은 JSON으로 초기 배치, 차량, 시작 키 등을 담는다. 각 행은 상태 키, 역방향 거리, 정방향 거리, 정방향 확장 수, 방문 수, 최대 큐 길이, 정방향 소요 시간(초), 이웃 수 순이다. check.jsonl의 rows도 같은 순서다. 보드와 차량 정보가 다른 성분 사이에는 같은 키가 있을 수 있다.

## 저장한 5회 해법 재현

아래 코드를 프로젝트 루트에서 가상환경의 Python으로 실행한다. 각 이동은 저장된 거리표에서 거리가 1씩 감소하는 이웃 중 첫 번째를 선택한다.

~~~python
import json
import h5py
from puzzle import Board, Vehicle
from search import descending_path

with h5py.File("results/p72/states.h5", "r") as f:
    ds = f["20261309"]
    meta = json.loads(ds.attrs["metadata"])
    board = Board(5, [Vehicle(**car) for car in meta["cars"]])
    distances = {int(row["key"]): int(row["distance"]) for row in ds[:]}
    for key in descending_path(board, distances, 10856):
        print(distances[key], *board.render(key), sep="\n")
~~~
