# Diabetes Risk Prediction --- End-to-End MLOps Platform on Minikube

**Project type:** Hands-on MLOps portfolio project\
**Environment:** Local Ubuntu + Docker + Minikube\
**Kubernetes namespace:** `day-14-project`\
**Project status:** Architecture and implementation plan agreed;
implementation in progress

------------------------------------------------------------------------

## 1. Project overview

Build a production-style, locally hosted MLOps platform for an
educational **Diabetes Risk Prediction** classification use case.

The project covers the machine-learning lifecycle and the operational
platform required to prepare data, train, track, register, serve, and
monitor a model. It will use a public or appropriately de-identified
dataset. It is an educational engineering project, not a clinically
validated diagnostic system.

The implementation will be built incrementally on Minikube. Each
component must be deployed, tested, and understood before adding the
next one.

## 2. Project objectives

By completing this project, we aim to demonstrate that we can:

1.  Prepare and version a machine-learning dataset.
2.  Train and evaluate a diabetes-risk classification model.
3.  Track experiments, parameters, metrics, and artifacts with MLflow.
4.  Register and version models in the MLflow Model Registry.
5.  Package a prediction API and its dependencies in Docker.
6.  Deploy and operate the API on Kubernetes.
7.  Persist MLflow metadata and model artifacts beyond Pod restarts.
8.  Monitor application, infrastructure, and data/model behaviour.
9.  Diagnose failures and recover services using operational procedures.
10. Explain the architecture and engineering decisions in MLOps
    interviews.

## 3. Agreed technology stack

  --------------------------------------------------------------------------
  Area                    Technology                 Intended use
  ----------------------- -------------------------- -----------------------
  Programming             Python                     Data preparation,
                                                     training, API and
                                                     automation

  Machine learning        scikit-learn               Diabetes-risk
                                                     classification

  Dataset versioning      DVC                        Track dataset versions
                                                     and reproducibility

  Experiment tracking     MLflow Tracking            Record parameters,
                                                     metrics, runs and
                                                     artifacts

  Model management        MLflow Model Registry      Register and version
                                                     candidate models

  Metadata database       PostgreSQL                 MLflow backend metadata
                                                     store

  Artifact storage        Persistent-volume-backed   Store MLflow artifacts
                          storage                    and model files

  API                     FastAPI                    Serve model predictions

  Containerization        Docker                     Package training/API
                                                     workloads

  Orchestration           Kubernetes on Minikube     Run and manage
                                                     workloads locally

  Configuration           ConfigMaps and Secrets     Separate application
                                                     configuration from
                                                     sensitive values

  Networking              Kubernetes Service and     Internal service
                          Ingress                    discovery and HTTP
                                                     access

  Storage                 PersistentVolumes and      Retain selected data
                          PersistentVolumeClaims     and artifacts

  Identity and access     ServiceAccounts and RBAC   Apply least-privilege
                                                     Kubernetes permissions

  Data/model monitoring   Evidently AI               Evaluate data quality
                                                     and detect drift

  Metrics collection      Prometheus                 Collect application and
                                                     infrastructure metrics

  Dashboards              Grafana                    Visualize metrics and
                                                     operational health

  CI/CD extension         GitHub Actions             Automate tests, image
                                                     builds and deployment
                                                     checks

  Log aggregation         Loki                       Centralize container
  extension                                          logs if time and
                                                     resources permit
  --------------------------------------------------------------------------

**Implementation priority:** Core ML and serving components first;
production operations and observability next; CI/CD and log aggregation
as extensions.

## 4. Target architecture

The platform has four logical areas:

1.  Development and CI/CD
2.  Model tracking, training and registry
3.  Kubernetes model-serving platform
4.  Monitoring and human-reviewed model governance

### 4.1 Architecture flow

``` mermaid
flowchart TB
    DEV["Developer"]
    GIT["Git repository<br/>Python, Dockerfiles, Kubernetes YAML"]
    CI["GitHub Actions<br/>(advanced extension)"]
    IMG["Docker image"]

    subgraph K8S["Minikube — namespace: day-14-project"]
        subgraph TRACK["MLflow tracking and model management"]
            PG[("PostgreSQL<br/>MLflow backend metadata")]
            MLF["MLflow Tracking Server<br/>UI and REST API"]
            ART[("Persistent artifact storage")]
            REG["MLflow Model Registry<br/>model versions"]
            MLF <--> PG
            MLF <--> ART
            PG --> REG
        end

        subgraph TRAIN["Model training workflow"]
            DATA["Public / de-identified<br/>diabetes dataset"]
            DVC["DVC<br/>dataset versioning"]
            JOB["Kubernetes Training Job"]
            PRE["Data validation<br/>and preprocessing"]
            FIT["scikit-learn training<br/>and evaluation"]
            DATA --> DVC --> JOB --> PRE --> FIT
        end

        subgraph SERVE["Model-serving workflow"]
            IN["Ingress"]
            SVC["ClusterIP Service"]
            DEP["FastAPI Deployment"]
            P1["Prediction API Pod"]
            P2["Prediction API Pod"]
            P3["Prediction API Pod"]
            IN --> SVC --> DEP
            DEP --> P1
            DEP --> P2
            DEP --> P3
        end

        CFG["ConfigMap"]
        SEC["Secret"]
        PVC["PersistentVolumeClaims"]
        RBAC["ServiceAccount and RBAC"]

        PVC -.-> PG
        PVC -.-> ART
        CFG -.-> DEP
        SEC -.-> DEP
        RBAC -.-> DEP
    end

    DEV --> GIT
    GIT -.-> CI
    CI -.-> IMG
    IMG -.-> DEP
    FIT -->|"log parameters, metrics and artifacts"| MLF
    FIT -->|"candidate model"| REG
    REG -->|"selected model version / artifact"| DEP

    PROM["Prometheus"]
    GRAF["Grafana"]
    EVID["Evidently AI<br/>data and drift reports"]
    LOKI["Loki<br/>(optional extension)"]

    DEP -.-> PROM
    PROM --> GRAF
    DATA -.-> EVID
    DEP -.-> EVID
    DEP -.-> LOKI
```

### 4.2 Important architecture notes

-   MLflow Tracking Server provides the tracking UI and API.
-   PostgreSQL stores MLflow backend metadata such as experiments, runs,
    parameters and metrics.
-   MLflow artifacts are stored separately in persistent artifact
    storage.
-   The MLflow Model Registry manages model versions and lifecycle
    metadata; it is not a separate model-serving server.
-   Training and inference are separate workloads. A Kubernetes Job can
    run training, while a Deployment runs the prediction API.
-   The prediction API must be able to retrieve the selected model
    artifact reliably. The exact model-delivery method will be designed
    and tested during implementation.
-   Evidently AI reports data quality and drift signals. A drift signal
    does not automatically prove that a model is inaccurate or that
    retraining is necessary.
-   Prometheus and Grafana monitor service and infrastructure metrics.
    They do not replace model-quality evaluation.
-   GitHub Actions and Loki are planned extensions, not prerequisites
    for the first working local platform.

## 5. Model and dataset plan

### 5.1 Use case

Train a binary classification model that estimates diabetes risk from
the input features available in the selected dataset.

### 5.2 Dataset

Start by evaluating a suitable public dataset, such as the Pima Indians
Diabetes dataset, while documenting its population-specific limitations.
Compare dataset suitability before finalizing it.

Do not use identifiable patient records or upload private healthcare
data to this educational project.

### 5.3 Model development

The model workflow will include:

1.  Dataset inspection and data dictionary review.
2.  Data validation and missing-value analysis.
3.  Train/test split with appropriate stratification.
4.  Preprocessing fitted on training data only.
5.  Baseline model training.
6.  Experiment comparison.
7.  Evaluation on held-out data.
8.  Model logging and registration in MLflow.

### 5.4 Evaluation metrics

Record and compare:

-   Precision
-   Recall
-   F1-score
-   ROC-AUC
-   Confusion matrix

For a risk-screening educational use case, examine recall and
false-negative behaviour carefully. Do not select a model based on
accuracy alone.

## 6. Implementation phases

  -----------------------------------------------------------------------
  Phase                   Workstream              Expected outcome
  ----------------------- ----------------------- -----------------------
  1                       Kubernetes foundation:  Understand resource
                          labels, selectors,      selection and
                          namespaces              organization

  2                       Dataset and model       Reproducible baseline
                          development             classifier

  3                       DVC                     Versioned dataset
                                                  workflow

  4                       MLflow tracking         Experiments,
                                                  parameters, metrics and
                                                  artifacts recorded

  5                       MLflow platform         Tracking Server with
                                                  PostgreSQL and
                                                  persistent artifact
                                                  storage

  6                       Model Registry          Registered and
                                                  versioned candidate
                                                  model

  7                       FastAPI and Docker      Containerized
                                                  model-serving API

  8                       Kubernetes serving      Deployment, ReplicaSet,
                                                  Service and multiple
                                                  API replicas

  9                       Configuration and       ConfigMaps, Secrets,
                          security                ServiceAccounts and
                                                  RBAC

  10                      Storage and ingress     Persistent storage and
                                                  external HTTP access

  11                      Monitoring              Prometheus, Grafana and
                                                  Evidently AI

  12                      Operations and recovery Failure simulations,
                                                  troubleshooting,
                                                  rollout and rollback

  13                      CI/CD extension         GitHub Actions tests,
                                                  image build and
                                                  deployment validation

  14                      Final validation and    End-to-end
                          documentation           demonstration and
                                                  project runbook
  -----------------------------------------------------------------------

Phases may be adjusted based on compatibility, local hardware capacity
and learning progress. Do not install every component at once.

## 7. Kubernetes namespace and working directory

Use the dedicated namespace:

``` bash
kubectl get namespace day-14-project
kubectl config set-context --current --namespace=day-14-project
kubectl config view --minify -o jsonpath='{..namespace}'
```

Suggested local project structure (to be created progressively):

``` text
day-14-project/
├── README.md
├── app/
│   ├── api/
│   └── training/
├── data/
│   └── README.md
├── models/
│   └── README.md
├── src/
│   ├── data/
│   ├── features/
│   └── training/
├── tests/
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.training
├── k8s/
│   ├── namespace.yaml
│   ├── configmap.yaml
│   ├── secret.yaml
│   ├── postgres/
│   ├── mlflow/
│   ├── training/
│   ├── serving/
│   ├── storage/
│   ├── ingress/
│   └── rbac/
├── monitoring/
│   ├── prometheus/
│   ├── grafana/
│   └── evidently/
├── dvc.yaml
├── params.yaml
└── requirements.txt
```

The structure is a target layout, not a requirement to create all
folders immediately.

## 8. Operational and failure-testing scenarios

The project should include controlled failure exercises and documented
recovery steps.

  -----------------------------------------------------------------------
  Scenario                            What to investigate
  ----------------------------------- -----------------------------------
  Incorrect image tag                 `ErrImagePull`, `ImagePullBackOff`,
                                      rollout status and events

  Readiness probe failure             Pod readiness and Service
                                      EndpointSlices

  Missing ConfigMap or Secret         Pod events and container
                                      configuration errors

  Model artifact missing              Application logs, mount path and
                                      model-loading behaviour

  MLflow unavailable                  Tracking client connectivity and
                                      server logs

  PostgreSQL unavailable              Backend-store connectivity and
                                      persistent data

  PVC not bound                       PVC events, PV capacity and storage
                                      class

  API Pod deleted                     ReplicaSet reconciliation and
                                      replacement Pod

  Resource exhaustion                 Requests, limits, QoS and Pod
                                      events

  Data drift detected                 Evidently report, investigation and
                                      retraining decision

  Failed release                      Rollout status, logs and rollback
                                      to known-good image/model
  -----------------------------------------------------------------------

## 9. Definition of done

The project is considered complete when we can demonstrate:

-   [ ] A documented and reproducible diabetes classification workflow.
-   [ ] Dataset versioning with DVC.
-   [ ] Multiple MLflow experiments with parameters, metrics and
    artifacts.
-   [ ] PostgreSQL-backed MLflow tracking and Model Registry.
-   [ ] Persistent artifact storage.
-   [ ] A registered model version selected for serving.
-   [ ] A Dockerized FastAPI prediction service.
-   [ ] At least two healthy Kubernetes API replicas.
-   [ ] Working Service routing and Ingress access.
-   [ ] Configuration and secrets managed separately.
-   [ ] Persistent model artifact availability after Pod recreation.
-   [ ] Prometheus metrics and Grafana dashboard.
-   [ ] An Evidently data/drift report.
-   [ ] A successful prediction smoke test.
-   [ ] At least one controlled incident, diagnosis and recovery.
-   [ ] A documented deployment and rollback procedure.

GitHub Actions and Loki are additional goals if the core platform is
stable and local resources permit.

## 10. Engineering principles and constraints

1.  **Build incrementally:** deploy and validate one component at a
    time.
2.  **Keep source of truth:** store Kubernetes manifests and project
    code in Git.
3.  **Use versioned images:** avoid relying on mutable `latest` tags for
    repeatable deployments.
4.  **Protect secrets:** do not commit real credentials or private keys.
    Kubernetes Secrets require appropriate access controls and
    encryption configuration; base64 encoding alone is not encryption.
5.  **Persist state:** use persistent storage for database and model
    artifacts that must survive Pod recreation.
6.  **Separate training and serving:** training should not run inside
    every API replica.
7.  **Validate before promotion:** evaluate candidate models before
    selecting them for serving.
8.  **Observe before automating:** establish reliable metrics and drift
    reports before building automatic retraining.
9.  **Test recovery:** a successful deployment is not enough;
    demonstrate how to diagnose and recover failures.
10. **Document evidence:** retain commands, outputs, decisions and
    lessons in the project notes.

## 11. Healthcare and model-use disclaimer

This project is for educational MLOps engineering and portfolio
demonstration only. It is not a medical device, diagnostic service or
clinically validated risk assessment system. Use public or appropriately
de-identified data, document dataset limitations and avoid presenting
model predictions as medical advice.

## 12. Immediate next step

Continue the Day 14 Kubernetes foundation in the `day-14-project`
namespace:

1.  Verify namespace and cluster state.
2.  Learn labels and selectors using small test resources.
3.  Verify Service-to-Pod selection with EndpointSlices.
4.  Continue with the remaining Kubernetes platform components.
5.  Introduce the diabetes model and MLflow after the foundation is
    understood.

------------------------------------------------------------------------

**Project principle:** Train → Track → Register → Deploy → Monitor →
Evaluate → Improve.
