FROM nginx:alpine

# Default backend hosts — overridden in Kubernetes manifests.
# In K8s these must be FQDNs (e.g. iot-vai-0.ed5ge-rise-default.svc.cluster.local)
# because nginx resolver does its own DNS lookups.
ENV GATEWAY_HOST=gateway
ENV VAI_HOST_0=video-ai-service
ENV VAI_HOST_1=_unused
ENV VAI_HOST_2=_unused
ENV VAI_HOST_3=_unused

# Install envsubst (gettext) so we can substitute runtime env into nginx config
RUN apk add --no-cache gettext

# Use a template nginx conf and substitute env vars at container start
COPY nginx.conf /etc/nginx/conf.d/default.conf.template

# Copy dashboard static files
COPY simple.html /usr/share/nginx/html/

EXPOSE 80

# At startup: extract DNS resolver from /etc/resolv.conf, envsubst, start nginx
CMD /bin/sh -c "\
  DNS_RESOLVER=\$(awk '/^nameserver/{print \$2; exit}' /etc/resolv.conf || echo '127.0.0.11'); \
  export DNS_RESOLVER; \
  envsubst '\$DNS_RESOLVER \$GATEWAY_HOST \$VAI_HOST_0 \$VAI_HOST_1 \$VAI_HOST_2 \$VAI_HOST_3' \
    < /etc/nginx/conf.d/default.conf.template \
    > /etc/nginx/conf.d/default.conf \
  && exec nginx -g 'daemon off;'"
