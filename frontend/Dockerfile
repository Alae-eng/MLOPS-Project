# Frontend image: the static page, served by nginx, which also forwards /api/ to the backend
# (one site for the browser: no cross-origin setup needed).
#   docker build -t cigen-frontend frontend/
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html style.css app.js /usr/share/nginx/html/
