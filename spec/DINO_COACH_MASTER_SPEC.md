# Dino-Coach — Collaborative Continual Learning & Neuroevolution Lab

## Master Implementation Specification / ТЗ для Codex и Claude Code

**Статус:** целевая спецификация обновления, не отчёт о выполненной реализации.  
**Репозиторий:** https://github.com/rchuvilev/dino-coach  
**Язык продукта:** сохранить существующий; пояснения и новые строки оформлять согласно действующей локализации.  
**Дата спецификации:** 2026-12-07.

## 0. Инструкция агенту

Ты senior full-stack/ML engineer, отвечающий за реализацию и проверку обновления в текущем репозитории. Работай с фактической рабочей копией, а не с предположениями о её структуре. Не ограничивайся выдачей плана или mock UI: реализуй работающие алгоритмы, интеграции, миграцию, тесты и документацию. Сначала прочитай AGENTS.md, CLAUDE.md и прочие инструкции репозитория. Учитывай пользовательские незакоммиченные изменения; не откатывай их, не раскрывай секреты, не выполняй destructive-команды и не изменяй production Upstash без отдельного разрешения. Не публикуй релиз и не пушь изменения без разрешения владельца.

Следуй KISS, DRY, YAGNI. Переиспользуй существующие модули и визуальные компоненты. Не вводи новый фреймворк UI, отдельный Python runtime, Docker или постоянно работающий ML backend без доказанной необходимости. Любое отклонение от ТЗ документируй: причина, альтернативы, последствия, результаты проверки. При конфликте требований приоритет: сохранность существующего прогресса, корректность обучения, безопасность записи, воспроизводимость, UX, производительность.

Веди `IMPLEMENTATION_STATUS.md` (или эквивалент существующего project tracker) с матрицей требований, статусом, файлами, тестами и оставшимися рисками. В конце каждого этапа выполняй соответствующие проверки. Не называй задачу завершённой, если алгоритм заглушен, веса не меняются, UI показывает выдуманные метрики, синхронизация не проверена или критерии приёмки не выполнены. Если среда не позволяет проверить конкретную интеграцию, явно обозначь BLOCKED и подготовь воспроизводимый тест.

### Исходный контекст и границы достоверности

В предыдущих обсуждениях были зафиксированы следующие характеристики текущего проекта: браузерная игра Dino с управляемым игровым циклом, структурированным восприятием, правилами, генетическим подбором генома, KNN и MLP learners; TensorFlow.js, Bun, статическая публикация, Upstash для совместного прогресса. Упоминались команды `share:inject`, `share:e2e`, `check:leaks`. На момент составления документа получить свежий checkout не удалось. Это ориентиры для аудита, не подтверждение актуального HEAD. Имена файлов, существующие ключи Redis, формы API, точная физика, версия библиотек и состав доступных действий должны быть установлены из кода. Не выдумывай отсутствующие функции.

## 1. Цель и продуктовые принципы

Одна игровая среда, единый контракт наблюдений и действий, несколько архитектур и способов обучения. Каждый посетитель браузера может продолжить обучение лучшего агента выбранного подхода и передать подтверждённое улучшение остальным. Проект одновременно игра, визуальная энциклопедия ML и воспроизводимая экспериментальная лаборатория.

- Local-first: симуляция, инференс и основное обучение работают на устройстве пользователя.
- Browser-native: установка Python или внешних ML-сервисов пользователю не нужна.
- Independent evolution: отдельный champion и lineage для каждой совместимой комбинации approach/architecture/benchmark.
- Continual learning: предыдущие знания не исчезают при перезагрузке, смене подхода или переходе к другому пользователю.
- Cooperative: асинхронный обмен проверенными checkpoints, не усреднение случайных весов.
- Educational: показывать реально измеряемые процессы и объяснять ограничения.
- Fair: сравнивать подходы на одинаковых версиях среды, наблюдениях, допустимых действиях и benchmark.
- Non-destructive: существующие данные, UI и функциональность сохраняются.
- Honest: улучшение не гарантировано на каждом шаге и не обязано быть бесконечным; экспериментальные подходы не выдаются за доказанно превосходящие.

## 2. Аудит перед изменениями (обязательный deliverable)

1. Зафиксировать HEAD, ветку, git status, версии runtime и package manager, команды запуска, тестирования, сборки, деплоя, security/leak checks.
2. Построить карту модулей: physics, RNG, tick-loop, perception, action executor, scoring, episode lifecycle, genome/evolution, KNN, MLP, training, persistence, sharing, UI, CI.
3. Установить: точное пространство действий (например run/jump/duck/fastdrop, но проверить семантику удержания/отпускания), признаки и их единицы, реальные типы learners, формат генома, условия принятия текущего champion.
4. Изучить Upstash: текущие ключи, JSON/binary формат, API, auth, ограничения, TTL, atomicity, текущие запросы, legacy-клиенты, конфигурацию тестовой базы. Не печатать токены или персональные данные.
5. Снять baseline: скриншоты desktop/mobile, доступные панели, реальные показатели текущего агента, FPS/steps per second, память, размер пакета, запросы sync; прогнать существующие тесты.
6. Проверить детерминизм при одинаковом seed, fixed timestep, последовательности действий и версию среды; выявить скрытую зависимость от wall clock, рендера, Math.random и browser throttling.
7. Подготовить `AUDIT.md`: список переиспользуемых модулей, риски, фактические контракты, план миграции и совместимости. Не менять внешние контракты до их фиксации.

## 3. Функциональные требования (ID для трассировки)

| ID | Требование |
|---|---|
| F01 | Существующий гибридный агент остаётся доступным по умолчанию и ведёт себя как до обновления при эквивалентных условиях. |
| F02 | Пользователь выбирает один из девяти подходов; выбранный approach сохраняется локально. |
| F03 | Каждый готовый подход самостоятельно управляет игрой, собирает опыт и изменяет обучаемое состояние. BC обучается от учителя; не обещать автономность без учителя. |
| F04 | Все подходы используют общий контракт environment/observation/action, с явным versioning. |
| F05 | Поддерживаются обучение с нуля (если нет checkpoint), resume, continual learning и явный reset только локальной ветки. |
| F06 | Обучение и инференс можно независимо приостанавливать; пользователь может наблюдать замороженный champion без обучения. |
| F07 | Challenger отделён от неизменяемого champion; неудачное обучение не уничтожает предыдущие знания. |
| F08 | Режим real-time и ускоренная/headless симуляция; одинаковая игровая физика. |
| F09 | Локальные checkpoints и настройки каждого подхода изолированы; переключение и reload не уничтожают прогресс. |
| F10 | Кооперация включается/выключается; офлайн обучение работает независимо от Upstash. |
| F11 | Отдельный глобальный champion на каждый подход и каждую совместимую версию архитектуры, benchmark и среды. |
| F12 | При первом использовании подхода загрузить совместимый global checkpoint; при его отсутствии безопасно инициализировать genesis. |
| F13 | Продолжать обучение загруженной модели, а не начинать заново; наследовать достаточные обучаемые параметры. |
| F14 | Публикация улучшения только после общего benchmark; одиночный рекорд хранится отдельно от promotion. |
| F15 | Atomic compare-and-promote, идемпотентность, отсутствие lost update, история и champion согласованы. |
| F16 | Не терять локального кандидата при получении более свежего remote champion; сначала оценить/попытаться опубликовать, затем решить, от какой модели продолжить. |
| F17 | История lineage содержит фактического родителя, прежнего champion, автора, улучшение, timestamps, версии и ссылку на checkpoint. |
| F18 | Запрашивать nickname при первом посещении, хранить в localStorage, позволять редактировать; отказаться можно и играть локально. |
| F19 | FingerprintJS с явным информированием/согласием; проектный псевдонимный UID для атрибуции, не authentication. |
| F20 | На каждом принятом достижении фиксировать nickname snapshot, UID, achievedAt, evaluatedAt, publishedAt и источник времени. |
| F21 | Карта эволюции каждого подхода показывает реальную ancestry, авторов, даты и прирост; история не переписывается при смене nickname. |
| F22 | Сравнение подходов по общему benchmark, времени, sample efficiency, latency, памяти, размеру модели и устойчивости. |
| F23 | Educational description каждого выбираемого подхода: что, как, зачем, что меняется, что наследуется, ограничения, нагрузка, автономность, практический потенциал. |
| F24 | Визуализация реально полученных диагностик, специфичных подходу; никаких фальшивых live weights/attention/scores. |
| F25 | Индивидуальные гиперпараметры, проверка диапазонов и совместимости; автоматический тюнинг с ограниченным бюджетом. |
| F26 | Публикация реальных изменений настроек вместе с checkpoint, возможность rollback к сохранённой версии. |
| F27 | Сохранить существующую эволюцию Upstash через неразрушающую миграцию. |
| F28 | Export/import совместимого локального checkpoint с валидацией, checksum и ограничением размера; импорт не означает автоматический global promotion. |
| F29 | Состояния загрузки, offline, pending sync, conflict, rejected, incompatible, rate-limited, corrupt и recovery доступны в UI. |
| F30 | Leaderboard авторов: принятые improvements, последний вклад; score gains сравнивать внутри совместимого benchmark/approach. |
| F31 | Смена подхода останавливает предыдущий trainer, отменяет задачи, освобождает tensors/workers, сохраняет состояние и исключает запись в чужой namespace. |
| F32 | Отображение текущего алгоритма, фазы обучения, выбранного действия, reward/loss и состояния sync; возможность скрыть тяжёлые визуализации. |
| F33 | Все девять подходов в финальной версии реально доступны; до готовности явно помечать недоступный подход, не подменять его другим. |
| F34 | Участник может удалить локальный профиль, отказаться от дальнейшей атрибуции, получить понятное описание публичной истории и процедуры удаления/анонимизации ранее опубликованного вклада. |

## 4. Архитектура: логические модули, не обязательные пути файлов

```mermaid
flowchart TD
  UI[Existing UI + selector] --> REG[Approach registry]
  REG --> POL[Policy / trainer]
  ENV[Shared Dino environment] --> OBS[Observation adapter]
  OBS --> POL
  POL --> ACT[Action executor]
  ACT --> ENV
  ENV --> EXP[Experience collector]
  EXP --> POL
  POL --> SNAP[Frozen snapshot]
  SNAP --> EVAL[Shared benchmark]
  EVAL --> CP[Checkpoint manager]
  CP --> IDB[(IndexedDB)]
  CP --> SYNC[Champion sync]
  ID[Contributor identity] --> SYNC
  SYNC --> API[Restricted promotion boundary]
  API --> REDIS[(Upstash)]
  REDIS --> MAP[Lineage and leaderboard]
  MAP --> UI
  POL --> DIAG[Diagnostics]
  DIAG --> UI
```

Отделить engine от rendering, decision от training, evaluation от exploration, persistence от model-specific serialization, identity от authentication. Переиспользовать текущие модули, не создавать дублирующий движок только ради benchmark, если существующий можно сделать детерминированным. Если потребуется headless adapter, обеспечить parity тестами.

### 4.1 Контракты (псевдо-TypeScript, адаптировать к реальному языку)

```ts
interface Environment {
  reset(seed: number): Observation;
  step(action: Action): Transition;
  dispose(): void;
}
interface Transition {
  observation: Observation;
  action: Action;
  reward: number;
  nextObservation: Observation;
  terminated: boolean;
  truncated: boolean;
  episodeId: string;
  tick: number;
}
interface LearningApproach {
  readonly descriptor: ApproachDescriptor;
  predict(obs: Observation, mode: 'train' | 'eval'): Action;
  observe(transition: Transition): void;
  train(budget: TrainingBudget, signal: AbortSignal): Promise<TrainingMetrics>;
  resetEpisode(): void;
  exportCheckpoint(kind: 'local' | 'portable'): Promise<Checkpoint>;
  importCheckpoint(checkpoint: Checkpoint): Promise<void>;
  diagnostics(): Diagnostics;
  dispose(): void;
}
interface ApproachDescriptor {
  id: string;
  architectureVersion: number;
  algorithmVersion: number;
  name: string;
  architecture: string;
  algorithm: string;
  description: EducationalDescription;
  capabilities: ApproachCapabilities;
  hyperparameters: HyperparameterDefinition[];
  metrics: MetricDefinition[];
}
```

Если tfjs backend или worker требует async predict, контракт адаптировать без нарушения порядка тиков. Snapshot не должен делить изменяемые tensors/arrays с trainer. `eval` исключает обучение и exploration, кроме явно определённой адаптации внутри эпизода у adaptive/SNN; такая адаптация начинается из одинакового snapshot и не переносится между benchmark episodes. Семантика terminal/truncated различается для bootstrap RL.

### 4.2 Registry и capabilities

Stable IDs: `evolution`, `knn`, `bc-mlp`, `dqn`, `ppo`, `gru-ppo`, `transformer`, `adaptive`, `snn`. Использовать registry и единые descriptors вместо девяти копий интерфейса и sync-кода. Capabilities: genome, gradientTraining, experienceMemory, recurrentState, attention, actionChunk, localPlasticity, spikes, actorCritic. Если старый код уже использует другие IDs, определить alias/migration, а не ломать сохранённые ссылки.

## 5. Среда, наблюдения, действия, reward

- Сохранить оригинальную физику, collision rules, score, генерацию препятствий и контроль пользователя.
- Единый fixed timestep; ускорение = больше шагов за wall-clock секунду, а не увеличение dt. В headless не рисовать canvas/DOM каждый тик.
- Детерминированный seeded RNG для генерации препятствий; отдельные RNG потоков exploration/training и benchmark. Не включать сведения о будущих препятствиях, скрытые seeds и oracle labels в observation.
- Признаки, если доступны: speed, относительная дистанция до препятствия, TTC, тип/ширина/высота, положение Dino, вертикальная скорость, grounded/airborne/ducking, наблюдаемые следующие препятствия. Фактический набор и нормализацию определить по аудиту. Все подходы получают одинаковую информацию в основном benchmark; memory/partial-observation эксперимент отдельной версией.
- Action space: проверить реальную семантику run/jump/duck/fastdrop, удержания клавиш, отмены и взаимоисключающих команд. Недопустимые действия mask одинаково для всех, документировать policy. Для PPO probability/log-prob должны учитывать mask. Если текущий агент пользуется privileged information, либо привести к общему контракту без регрессии, либо выделить legacy benchmark и не сравнивать напрямую.
- Reward MVP: нормированное положительное вознаграждение за продвижение/выживание, отрицательное за collision; дополнительный небольшой reward за безопасное преодоление препятствия только если он не дублирует цель и проверен. Не вознаграждать сам факт jump. Конкретные коэффициенты установить тестами, versioning обязателен. Не менять reward в середине сопоставимого эксперимента без регистрации конфигурации. Benchmark оценивает игровой результат независимо от training reward.
- Ограничить episode horizon и distinguish truncated vs terminated. Для бесконечного runner учитывать долю достигших потолка; не объявлять победителя только по одинаковым capped scores.

## 6. Девять полноценных learning approaches

Каждый подход имеет train loop, checkpoint round-trip, реальные изменяемые параметры, diagnostics, restore и продолжение обучения на другом клиенте. Начальные гиперпараметры ниже — рекомендации, не гарантированные оптимумы. Экспериментальные методы должны быть минимально реализуемыми, измеряемыми и честно маркированными.

### A01 — Evolution / Original hybrid (`evolution`)

**Что:** существующий гибрид правил, генома, KNN и MLP (уточнить по коду). **Как:** наследование, mutation, selection, оценка потомков; существующие learners обучаются по своему алгоритму. **Автономность:** высокая. **Нагрузка:** низкая (гипотеза). **Потенциал:** сильный baseline. **Ограничение:** ручные правила и локальные оптимумы.

Не переписывать действующие mutation/selection/learner algorithms без необходимости. Обернуть в общий контракт, обеспечить snapshot всего состояния, которое влияет на поведение. Перенести legacy champion без потери генома, KNN samples, MLP weights и прочих необходимых параметров. Diagnostics: активное правило, приоритет/порог, мутации, genome diff, learner outputs, population statistics. Checkpoint: genome, mutable learner state, normalization, tuning configuration; локально — текущая популяция/незаконченные попытки. Тест: эквивалентное решение legacy и wrapper на одинаковых наблюдениях, сохранение/восстановление, детерминированный тест мутации/отбора.

### A02 — KNN experience policy (`knn`)

**Что:** instance-based learning, не нейросеть. **Как:** сохраняет нормализованные наблюдения, действия и результаты; для каждого допустимого действия оценивает return по ближайшим случаям. Использовать distance-weighted estimate с min support и fallback при отсутствии примеров. Exploration собирает альтернативы; delayed outcome назначается по n-step/episodic return, а не случайной метке «успех» на каждом тике. **Автономность:** высокая при наличии exploration/reward. **Нагрузка:** низкая–средняя, зависит от количества записей. **Потенциал:** исследование памяти. **Ограничения:** размер базы, обобщение, latency.

Ограничить память, например начальный cap 5–20k samples локально, portable cap согласовать с лимитами Upstash. Сохранить разнообразие редких/неудачных ситуаций, не только победы; eviction/reservoir/stratified sampling. K=5 как начальная настройка, ε=0.1, feature normalization и distance metric фиксируются. Checkpoint: достаточная база примеров для воспроизведения policy, labels/returns, feature normalization, K и retrieval config. Diagnostics: число samples, ближайшие примеры, distance, per-action return, exploration. Тест: новый опыт меняет оценку действия, cap соблюдается, restored policy совпадает.

### A03 — MLP + Behavioral Cloning (`bc-mlp`)

**Что:** supervised imitation policy, компактный MLP. **Как:** генерировать пары (observation, teacher action) с помощью замороженного совместимого Evolution champion; categorical cross-entropy для взаимоисключающих действий, Adam, train/validation split по эпизодам. Архитектура пример: D→64→32→A; при D=8, A=4 это 2788 параметров. Normalization, class imbalance, редкие jump/duck, causal alignment. Не использовать будущие состояния в признаках. **Автономность:** ограничена учителем. **Нагрузка:** низкая. **Потенциал:** быстрый warm start. **Ограничение:** covariate shift и отсутствие гарантии превосходства над учителем.

Учитель versioned; при новом teacher checkpoint продолжить обучение на обновлённых и разнообразных примерах. Опционально DAgger: учитель размечает состояния, посещённые student. Не выдавать pure BC за RL. Если добавлять RL к BC-MLP, это новый явно именованный алгоритм/линия. Начальные lr=1e-3, batch=64/128. Checkpoint: weights/bias, optimizer state при поддержке, normalization, teacher ID, config. Diagnostics: loss, validation accuracy и per-action recall, teacher/student disagreement, rollout fitness, weight delta. Тест: loss на контролируемом датасете снижается, веса меняются, teacher заморожен, импорт модели сохраняет logits.

### A04 — DQN (`dqn`)

**Что:** value-based RL для дискретных действий. **Как:** Q-network (линейный выход, не softmax), epsilon-greedy exploration, replay buffer, frozen target network, Huber loss; y=r+gamma*(1-terminated)*max Q_target(s',a'). Можно Double DQN для уменьшения overestimation (фиксировать algorithmVersion). Корректный action mask, target sync, warm-up, minibatches, gradient clipping при необходимости. **Автономность:** высокая. **Нагрузка:** низкая–средняя. **Потенциал:** сильный кандидат для простой игры, гипотеза.

Старт D→64→32→A, lr=1e-3/3e-4, gamma=0.99, batch=64, replay cap ~20k, ε schedule (не обнулять exploration навсегда), target sync каждые ~500 gradient steps — измерить и подобрать. При импорте target network/optimizer восстанавливать либо явно инициализировать из online и документировать warm resume. Portable checkpoint: online weights, target weights (или формально описанный reset), optimizer state если совместим, normalization, training counters/schedule. Replay local; небольшая общая репрезентативная выборка опционально. Diagnostics: raw Q-values (не вероятности, могут быть отрицательными), ε, TD error, loss, buffer size, target updates, weight norm/delta. Тест: Bellman targets на toy transitions, terminal masking, target isolation, обучение с ненулевым gradient и round-trip.

### A05 — PPO (`ppo`)

**Что:** on-policy Actor-Critic. **Как:** actor logits и critic scalar V; sample masked categorical actions при training, хранить old log-prob/value; rollout, GAE, normalized advantages, clipped policy objective, value loss, entropy bonus, minibatch epochs. Не использовать replay как DQN. Bootstrap truncations, не bootstrap true terminals. Eval mode deterministic argmax или заранее фиксированный sampling protocol, общий benchmark документирует режим. **Автономность:** высокая. **Нагрузка:** средняя. **Потенциал:** исследование policy optimization.

Старт lr=3e-4, gamma=.99, lambda=.95, clip=.2, entropy=.01, rollout 512–2048, epochs 3–4, batch 64, clip gradient norm .5 — подобрать по browser budget. Checkpoint: actor/critic и shared trunk weights, optimizer state/config, normalization. Не переносить stale rollouts после смены policy. Diagnostics: action probabilities, value, advantage, entropy, KL estimate, clip fraction, actor/value loss, weight delta. Тест: PPO ratio/clipping, GAE, masking, gradient flow в обе головы, stale rollout discard.

### A06 — GRU + recurrent PPO (`gru-ppo`)

**Что:** recurrent actor-critic с памятью. **Как:** GRU hidden state передаётся между тиками; PPO обучается на contiguous sequences через BPTT, не на случайно перемешанных отдельных тиках. Хранить начальные hidden states/masks для rollout, reset на boundaries, padding mask при необходимости, truncated BPTT. **Автономность:** высокая. **Нагрузка:** средняя. **Потенциал:** при неполной наблюдаемости; в полной среде память может быть избыточна.

Старт hidden 32–64, unroll 16–32. Checkpoint: recurrent weights, actor/critic, optimizer/config; hidden state текущего эпизода не наследовать глобально. Diagnostics: hidden state norms/heatmap (реальные), sequence length, actor/critic metrics, gradient. Тест: reset, зависимость output от истории, sequence masking, recurrent weights update, round-trip на одной последовательности.

### A07 — Tiny Transformer + BC/PPO (`transformer`)

**Что:** causal attention над историей наблюдений, action chunking. Миниатюрная концептуальная аналогия Syte-80M, не копия её закрытой интеграции. **Как:** pretrain на teacher trajectories, затем PPO на собственных rollout. Causal mask; context 16–32, dModel 32–64, heads 2–4, layers 1–2, FFN ~2*dModel, horizon 4–8 как старт. Предсказывать действия без утечки будущего. **Автономность:** высокая после включения RL (BC необязательный warm start при корректной инициализации). **Нагрузка:** повышенная. **Потенциал:** исследовательский; не ожидать автоматически превосходства MLP.

Action chunks: выбрать и явно реализовать корректную схему PPO. Вариант A: chunk head autoregressive categorical, выполнить фиксированный K-step macro-action, записать совместный log-prob исполненных действий, discounted chunk return и gamma^K bootstrap; при terminal/truncation mask неисполненных действий. Вариант B: replanning каждый тик, RL objective только для реально исполненного первого action, а future heads обучаются BC/auxiliary loss; не утверждать, что PPO оптимизирует весь неисполненный chunk. Если используется committed prefix, учесть его в логировании и оценке. Зафиксировать выбранный вариант, тестировать согласованность. Checkpoint: все trainable projections/embeddings/FFN/heads/critic, optimizer, architecture config, normalization, teacher reference. Episode context/cache transient. Diagnostics: causal attention, context window, action plan и actual executed prefix, entropy/loss, latency, weight changes. Тест: causal invariance, action horizon shape, корректный log-prob/credit assignment, реальное обучение attention weights, импорт.

### A08 — Adaptive Stateful Neural Network (`adaptive`)

**Что:** биологически вдохновлённые нейроны с динамическим состоянием, индивидуальными параметрами и пластичностью. **Как:** минимальная реализуемая recurrent/stateful network с bounded activations, динамическими порогами и reward-modulated local plasticity. Внешняя нейроэволюция подбирает долгосрочные weights/thresholds/decay/plasticity. Пример, не обязательная формула: h_t=(1-alpha)*h_prev+alpha*tanh(Wx+Uh_prev-b_t), b_t=bounded(b0+adaptation), eligibility e_ij=lambda*e_prev+pre_i*post_j, deltaW=eta*rewardSignal*e_ij с clipping/decay. Reward baseline/normalization и конкретный credit assignment документировать. **Автономность:** экспериментальная. **Нагрузка:** измерить. **Потенциал:** проверка гипотез о свойствах нейронов.

Разделить slow heritable parameters и fast episode state. Явно решить, какие acquired synaptic changes консолидируются между эпизодами. Evaluation: frozen initial parameters, одинаковая политика локальной адаптации, reset fast state на seed; не изменять global checkpoint в benchmark. Сохранять consolidated weights, neuron-specific parameters, mutation/learning rules, topology/config если меняется. Топологическая эволюция необязательна в первой реализации; фиксированный граф допустим, если не заявлять self-rewiring. Diagnostics: per-neuron state, thresholds, local update magnitude, eligibility, saturation, genome/mutation. Ablations: static network vs state vs plasticity vs full при сопоставимом бюджете. Тест: bounded state, локальные веса действительно меняются в ответ на eligibility/reward, no NaN, reset, checkpoint restore. Не заявлять доказанную эффективность до benchmark.

### A09 — Spiking Neural Network (`snn`)

**Что:** LIF-like neurons и дискретные spikes. **Как:** кодировать признаки нормированным current/rate encoding; интегрировать membrane potential с leak, threshold/reset и при необходимости refractory; action readout по spike count/filtered activity. Reward-modulated STDP (pre/post traces, eligibility, delayed reward) либо чётко указанное surrogate-gradient RL; базовый вариант R-STDP, опциональная эволюция для устойчивости. **Автономность:** экспериментальная. **Нагрузка:** зависит от sim substeps/runtime; браузер не neuromorphic accelerator. **Потенциал:** исследование локального событийного обучения.

Документировать equations, time constants, reward baseline, bounds, reset, encoding/decoding, no-spike fallback. Не использовать псевдо-SNN поверх неизменной rule policy. При отсутствии improvement в ограниченном budget честно показывать результат, а не имитировать. Checkpoint: synaptic weights, thresholds, time constants, encoding/readout и plasticity config, consolidated state. Transient membrane/traces сбрасывать для нового эпизода. Diagnostics: raster plot, membrane potential, spike rate, weight delta, eligibility, reward. Тест: LIF spike/reset, STDP timing/direction на контролируемой последовательности, reward modulation, bounds, restore.

## 7. Непрерывное обучение, настройка и lifecycle

```mermaid
flowchart TD
  A[Restore local and global] --> B[Fork challenger with parentId]
  B --> C[Collect experience]
  C --> D[Train actual parameters]
  D --> E[Freeze candidate snapshot]
  E --> F[Benchmark candidate]
  F --> G{Confirmed improvement?}
  G -->|No| H[Continue / budgeted retry / rollback]
  H --> C
  G -->|Yes| I[Save local improved checkpoint]
  I --> J[Atomic global promotion if opted in]
  J --> K[Adopt accepted champion / new fork]
  K --> B
```

- Champion is immutable. Challenger starts from a known checkpoint; its `parentCheckpointId` records actual ancestry, not whichever champion happens to be current at submission.
- Separate local champion and global champion. During offline training keep durable pending candidate and lineage metadata; reconcile on reconnect; stale parent may still yield a better candidate. Never relabel ancestry.
- Trigger eval periodically (e.g. after N episodes or gradient updates) and on promising training results; debounce to avoid excessive cost. Training score is diagnostic, not comparable fitness.
- Use a bounded scheduler, time budgets, yield to UI, stop/pause/resume, AbortSignal; do not train indefinitely inside a single synchronous task. Browser hidden tab/suspend cannot be assumed to keep training; save periodically.
- `trainingMode`: watch champion / train challenger; `cooperation`: off/local or sync opted in; `speed`: existing values plus fast/headless if supported. Keep distinct controls.
- Hyperparameter tuning: baseline training config vs a small number of bounded variants, inherit compatible weights, evaluate under same budget. Auto-tune opt-in/default consistent with existing UX, no silent destructive reset. Tune lr, epsilon schedule, K, entropy, mutation scale etc within validated ranges. Changing tensor dimensions, action/observation schema, architecture shape creates new version/line or requires explicit validated conversion; do not treat it as a normal mutation of compatible weights.
- Fine-tuning means continue weight updates on new distributions/tasks. For the core benchmark keep task fixed; curriculum experiments (higher speed, partial observability) versioned separately.
- Guardrails: detect non-finite tensors/rewards, exploding loss, invalid actions, memory growth; reject corrupted candidate and restore known-good state. Bound all queues/buffers. Record training counters as per-contribution vs lifetime; avoid double counting inherited steps.
- Exploration/diversity: no endless decrease to zero for all contributors; allow independent restarts/local islands with explicit ancestry. Elite pool, federated averaging and global trajectory sharing are future extensions, not MVP dependencies. Champion selection is not classical federated averaging.

## 8. Benchmark and promotion policy

### 8.1 Fair evaluation

Use a shared benchmark version containing environment version, observation/action schema, seed set, horizon, score definition, evaluation policy, aggregation, and tie rule. Initial proposal: 32 seeds, same conditions for all candidates and champion, fixed cap, median and lower-tail p10. Define exact quantile interpolation and numeric precision in code; proposed fitness = 0.7*median + 0.3*p10. Also record mean, min, max, score distribution, successes/cap rate, episode count and duration. Existing champion cannot be compared against a new fitness formula without reevaluation. Keep legacy score/benchmark metadata intact.

Training seeds must be distinct from evaluation seeds. Use a development validation seed set and separate held-out seed suite for release/generalization, to limit overfitting by repeated promotion. Fixed public seed sets do not prevent adversarial overfitting; do not claim hidden test security from browser JS. For stochastic policy evaluation fix random streams or use enough repeated runs. Do not include render latency in score. Compare training efficiency on same environment steps and separately wall time/device; hardware differences make time-based results contextual.

Promotion: candidate passes schema/checksum/finite checks; verified benchmark improvement exceeds documented minimum margin (initial e.g. > max(1 point, 0.5% of incumbent fitness), configurable/versioned); no regression safety condition if adopted (document exact criterion). Use deterministic tie rule; equal score does not promote. If noise significant, paired seeds/re-evaluate more episodes; don't report statistical significance without method and sample. New genesis handling explicit. Candidate can be published only after evaluation completes; never promote a live mutable object.

### 8.2 Two different records

- Personal/global run record: highest single episode score, achievedAt, contributor, checkpoint/episode reference. Display as record, not proof of a stronger policy. For optional global run leaderboard define validation and bounded retention; avoid writing every episode.
- Evolution event: only accepted benchmark improvement. Store benchmark statistics, checkpoint, ancestry, contributor, achievedAt/evaluatedAt/publishedAt. `achievedAt` = client time of candidate achievement/frozen snapshot (or run record trigger, documented); `evaluatedAt` = client completion time; `publishedAt` = trusted service/Redis time where available. If no trusted time source, mark unverified rather than pretending. UTC Unix ms, locale formatting for UI.

### 8.3 Evidence of learning

For each approach record before/after fixed evaluation, seed list/version, number of steps/updates, actual parameter/experience delta, loss/reward where meaningful, wall time, device/backend. Automated toy learning tests must prove parameter updates and meaningful direction on controlled data. In Dino empirical performance is measured, not guaranteed; if no statistically robust gain, document plateau or failure and tune/debug. No artificial reward or benchmark changes to manufacture success. Include at least 3 independent training seeds for comparative report if feasible; show budget and limitations. Compare current legacy agent with wrapped version as regression gate.
