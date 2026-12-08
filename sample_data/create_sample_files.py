import os
from pathlib import Path
import docx
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

SAMPLE_DIR = Path(__file__).resolve().parent

def create_docx():
    doc_path = SAMPLE_DIR / "distributed_database_troubleshooting.docx"
    doc = docx.Document()
    doc.add_heading("Distributed Database Troubleshooting and Concurrency Control", level=0)
    
    doc.add_heading("1. PostgreSQL Lock Contention and Deadlock Resolution", level=1)
    doc.add_paragraph(
        "In high-throughput relational databases, concurrent write transactions can encounter lock contention. "
        "PostgreSQL uses Multi-Version Concurrency Control (MVCC) to ensure readers do not block writers. "
        "However, exclusive row locks acquired via SELECT FOR UPDATE can form cyclic wait dependencies."
    )
    doc.add_paragraph(
        "Diagnostic Code DB-DEADLOCK-409:\n"
        "Error DB-DEADLOCK-409 indicates that transaction T1 holds lock on Row A waiting for Row B, "
        "while transaction T2 holds lock on Row B waiting for Row A. The PostgreSQL lock manager detects the cycle "
        "after deadlock_timeout (default 1000ms) and aborts the younger transaction."
    )
    doc.add_paragraph(
        "Remediation: Enforce a strict alphabetical or primary-key ordering for resource acquisition, "
        "and wrap operations in retry loops with exponential backoff."
    )

    doc.add_heading("2. Connection Pool Starvation and Sizing Guidelines", level=1)
    doc.add_paragraph(
        "Diagnostic Code DB-CONN-TIMEOUT-1002:\n"
        "Error DB-CONN-TIMEOUT-1002 occurs when application microservices request a database connection "
        "from PgBouncer or HikariCP connection pool, but all active pool slots are exhausted. "
        "Max wait timeout threshold (5000ms) is reached."
    )
    doc.add_paragraph(
        "Remediation: Set pool_size using the formula ((core_count * 2) + effective_spindle_count) "
        "and ensure slow queries are optimized using pg_stat_statements."
    )

    doc.save(str(doc_path))
    print(f"Created DOCX: {doc_path}")

def create_pdf():
    pdf_path = SAMPLE_DIR / "incident_response_error_codes.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=15
    )
    heading_style = ParagraphStyle(
        'DocHeading',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0f766e"),
        spaceBefore=12,
        spaceAfter=8
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=8
    )

    story = []
    story.append(Paragraph("Enterprise Infrastructure Diagnostic Error Catalog", title_style))
    story.append(Paragraph("Standard Operating Procedure for Production Incident Response & Code Resolution", body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Security & Authentication Failures", heading_style))
    story.append(Paragraph(
        "<b>Code SEC-AUTH-901:</b> Token Expiration & Cryptographic Signature Mismatch. "
        "Triggered when an incoming API bearer JWT token has expired past the leeway window "
        "or was signed with an unverified RSA public key fingerprint. "
        "Action: Refresh client token via OAuth2 /token endpoint and verify JWKS rotation endpoints.",
        body_style
    ))

    story.append(Paragraph("2. Container & Cluster Evictions", heading_style))
    story.append(Paragraph(
        "<b>Code KUBE-POD-OOM:</b> Kubernetes Pod Memory Limit Exceeded (Exit Code 137). "
        "The cgroup memory boundary configured for the container was exceeded by the workload heap. "
        "Action: Increase resources.limits.memory in the deployment manifest and inspect heap dumps.",
        body_style
    ))

    story.append(Paragraph("3. Networking & Service Discovery", heading_style))
    story.append(Paragraph(
        "<b>Code NET-DNS-FAIL-502:</b> CoreDNS Upstream Query Timeout. "
        "Internal Kubernetes cluster DNS resolution on UDP port 53 timed out after 3 retries. "
        "Action: Scale CoreDNS replicas and enable NodeLocal DNSCache daemonsets.",
        body_style
    ))

    story.append(Paragraph("4. In-Memory Cache Failures", heading_style))
    story.append(Paragraph(
        "<b>Code CACHE-REDIS-OOM-808:</b> Redis Out-Of-Memory Eviction Error. "
        "Redis cluster reached maxmemory limit and no keys could be evicted under the current volatile-lru policy. "
        "Action: Increase cluster RAM allocation or switch eviction policy to allkeys-lru.",
        body_style
    ))

    doc.build(story)
    print(f"Created PDF: {pdf_path}")

if __name__ == "__main__":
    create_docx()
    create_pdf()
