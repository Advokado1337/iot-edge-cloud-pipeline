FROM nginx:alpine

# Default backend host for Docker Compose; overridden in Kubernetes manifest
ENV GATEWAY_HOST=gateway

# Install envsubst (gettext) so we can substitute runtime env into nginx config
RUN apk add --no-cache gettext

# Use a template nginx conf and substitute GATEWAY_HOST at container start
COPY nginx.conf /etc/nginx/conf.d/default.conf.template

# Copy dashboard static files
COPY simple.html /usr/share/nginx/html/

EXPOSE 80

CMD /bin/sh -c "envsubst '\$GATEWAY_HOST' < /etc/nginx/conf.d/default.conf.template > /etc/nginx/conf.d/default.conf && exec nginx -g 'daemon off;'"
