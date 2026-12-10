$(function() {
  const source = document.getElementById("autoComplete");
  const toggleButton = function(value) {
    $(".movie-button").attr("disabled", !value || value.trim() === "");
  };

  if (source) {
    source.addEventListener("input", function(e) {
      toggleButton(e.target.value);
    });
  }

  $(".movie-button").on("click", function() {
    var title = $(".movie").val();
    if (!title || title.trim() === "") {
      $(".results").hide();
      $(".fail").show();
    } else {
      load_details(title.trim());
    }
  });
});

function recommendcard(e) {
  var title = e.getAttribute("title");
  if (title) {
    load_details(title);
  }
}

function load_details(title) {
  $("#loader").fadeIn();
  $.ajax({
    type: "POST",
    url: "/api/movie-bundle",
    contentType: "application/json",
    data: JSON.stringify({ title: title }),
    success: function(bundle) {
      if (!bundle || !bundle.found) {
        $(".fail").show();
        $(".results").hide();
        $("#loader").fadeOut();
        return;
      }
      $(".fail").hide();
      $(".results").show();
      render_recommendations(bundle);
    },
    error: function(xhr) {
      if (xhr.status === 404) {
        $(".fail").show();
        $(".results").hide();
      } else {
        alert("Unable to fetch movie recommendations. Please try again.");
      }
      $("#loader").fadeOut();
    }
  });
}

function render_recommendations(bundle) {
  var details = {
    title: bundle.title,
    cast_ids: JSON.stringify(bundle.cast_ids || []),
    cast_names: JSON.stringify(bundle.cast_names || []),
    cast_chars: JSON.stringify(bundle.cast_chars || []),
    cast_profiles: JSON.stringify(bundle.cast_profiles || []),
    cast_bdays: JSON.stringify(bundle.cast_bdays || []),
    cast_bios: JSON.stringify(bundle.cast_bios || []),
    cast_places: JSON.stringify(bundle.cast_places || []),
    imdb_id: bundle.imdb_id || "",
    poster: bundle.poster || "",
    genres: bundle.genres || "N/A",
    overview: bundle.overview || "",
    rating: bundle.rating || "N/A",
    vote_count: bundle.vote_count || "0",
    release_date: bundle.release_date || "N/A",
    runtime: bundle.runtime || "N/A",
    status: bundle.status || "Released",
    rec_movies: JSON.stringify(bundle.rec_movies || []),
    rec_posters: JSON.stringify(bundle.rec_posters || [])
  };

  $.ajax({
    type: "POST",
    data: details,
    url: "/recommend",
    dataType: "html",
    complete: function() {
      $("#loader").fadeOut();
    },
    success: function(response) {
      $(".results").html(response);
      $("#autoComplete").val("");
      $(".movie-button").attr("disabled", true);
      $(window).scrollTop(0);
    },
    error: function() {
      alert("Failed to render movie recommendation details.");
    }
  });
}
