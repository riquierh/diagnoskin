run_api:
	uv run uvicorn api.fast:app --reload

docker_build_local:
	docker build -t diagnoskin-api:dev .

docker_run_local:
	docker run -p 8001:8080 diagnoskin-api:dev

docker_build_gcpimage:
	docker build \
  --platform linux/amd64 \
  -t ${GAR_IMAGE_NAME}:prod .

docker_run_gcpimage:
	docker run -p 8001:8080 ${GAR_IMAGE_NAME}:prod

docker_push:
	docker push ${GAR_IMAGE_NAME}:prod

docker_deploy:
	gcloud run deploy \
  --image ${GAR_IMAGE_NAME}:prod \
  --region ${GCP_REGION}

train_vgg:
	nohup python -m diagnoskin.images.model_flow vgg

train_big_cnn:
	nohup python -m diagnoskin.images.model_flow big_cnn
