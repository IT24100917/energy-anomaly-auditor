# Energy Auditor - AWS Lambda container image.  Build context = the project root (`cdk deploy` does this for you).
FROM public.ecr.aws/lambda/python:3.12

# LightGBM needs the OpenMP runtime, which the minimal Lambda base image does not include.
# (the minimal Amazon Linux 2023 image provides `dnf` as an alias of `microdnf`; either works)
RUN (dnf install -y libgomp || microdnf install -y libgomp) && (dnf clean all || microdnf clean all || true)

COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt

# The feature code is YOUR src/features.py: training and serving must use the very same file.
COPY src/__init__.py src/features.py ${LAMBDA_TASK_ROOT}/src/
COPY energy_auditor ${LAMBDA_TASK_ROOT}/energy_auditor
COPY model_bundle ${LAMBDA_TASK_ROOT}/model_bundle
COPY aws/lambda_handler.py ${LAMBDA_TASK_ROOT}/lambda_handler.py

# The Lambda file system is read-only except /tmp; matplotlib wants somewhere to keep its font cache.
ENV MPLCONFIGDIR=/tmp/matplotlib \
    AUDITOR_MODEL_DIR=${LAMBDA_TASK_ROOT}/model_bundle \
    PYTHONDONTWRITEBYTECODE=1

# Make the BUILD fail (on your machine, with a readable error) if this image cannot run the engine:
# imports, model loading, normal pattern, detection, explanation and report generation, on a tiny synthetic building.
RUN python -W ignore -m energy_auditor selftest

CMD ["lambda_handler.handler"]
