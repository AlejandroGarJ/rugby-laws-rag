# rugby-laws-rag: web interface

Angular app for the RAG API. It sends questions to the FastAPI backend and
shows the answer with clickable citations, the law clauses they point to
(highlighted inside the retrieved excerpts), a link to the page of the
official PDF, and which retriever (vector or keyword) found each excerpt.

```bash
npm ci
npm start        # http://localhost:4200, proxies /api to localhost:8000
npm test -- --watch=false
npm run build    # dist/web/browser, served by the API in the Docker image
```
