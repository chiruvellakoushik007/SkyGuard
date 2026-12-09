
/* =========================================
   SKyGUARD 2.0 - MAIN JAVASCRIPT
========================================= */

document.addEventListener("DOMContentLoaded", function () {

    // Sidebar mobile navigation
    const menuToggle = document.getElementById("menuToggle");
    const sidebar = document.getElementById("sidebar");

    if (menuToggle && sidebar) {
        menuToggle.addEventListener("click", function () {
            sidebar.classList.toggle("open");
        });
    }

    // Close sidebar when clicking outside on mobile
    document.addEventListener("click", function (event) {
        if (
            window.innerWidth <= 768 &&
            sidebar &&
            menuToggle &&
            !sidebar.contains(event.target) &&
            !menuToggle.contains(event.target)
        ) {
            sidebar.classList.remove("open");
        }
    });

    // Date filter validation
    const startDate = document.getElementById("startDate");
    const endDate = document.getElementById("endDate");

    if (startDate && endDate) {
        startDate.addEventListener("change", function () {
            endDate.min = startDate.value;
        });

        endDate.addEventListener("change", function () {
            startDate.max = endDate.value;
        });
    }

    // Table search
    document.querySelectorAll("[data-table-search]").forEach(function (search) {

        const table = document.querySelector(
            search.dataset.tableSearch
        );

        if (!table) return;

        search.addEventListener("input", function () {
            const query = search.value.toLowerCase();

            table.querySelectorAll("tbody tr").forEach(function (row) {
                row.style.display = row.textContent
                    .toLowerCase()
                    .includes(query) ? "" : "none";
            });
        });
    });

});
