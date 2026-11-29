FROM golang:1.24-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY main.go ./
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -o /out/shortcuthunter-api .

FROM alpine:3.22
RUN adduser -D -H -u 10001 shortcuthunter \
    && mkdir /storage \
    && chown shortcuthunter /storage
COPY --from=build /out/shortcuthunter-api /usr/local/bin/shortcuthunter-api
COPY --from=demo /demo /demo
ENV API_BIND=0.0.0.0 DATA_DIR=/storage
USER 10001
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/shortcuthunter-api"]
